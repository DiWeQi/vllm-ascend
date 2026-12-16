"""Exact EP4 W8A8 pilot for DeepSeek-V4-Flash-0731 on four A2 devices."""

import json
import os
import re
import time
import traceback
from contextlib import ExitStack
from pathlib import Path

import acl
import torch
import torch_npu
from safetensors import safe_open

ROOT = Path(os.environ["P4_MODEL"])
RUN = Path(os.environ["P4_RUN"])
COUNT = int(os.environ.get("P4_LAYERS", 43))
SLOTS = int(os.environ.get("P4_SLOTS", 24))
CHECK = os.environ.get("P4_CHECK", "0") == "1"
AUDIT = os.environ.get("P4_AUDIT", "0") == "1"
GRAPH = os.environ.get("P4_GRAPH", "0") == "1"
DMA_STREAM = None
SUBSCRIBED = set()
MODE = "pool"
W = (16 << 20, 8 << 20)
POOL = None
INDEX = None
TRACE = []
INITIAL = time.monotonic()
MATRICES = ("w13_weight", "w2_weight")
SCALES = tuple(w + suffix for w in MATRICES for suffix in ("_scale", "_offset"))
EXPERT = re.compile(r"^layers\.(\d+)\.ffn\.experts\.\d+\.w[123]\.weight(?:_scale|_offset)?$")
LAYER = re.compile(r"^(?:model\.)?layers\.(\d+)\.")


def validate_dimensions(n, hidden, intermediate):
    if (n, hidden, intermediate) != (64, 4096, 2048) or not 6 <= SLOTS < 64:
        raise ValueError(f"Unsupported P4 layout {(n, hidden, intermediate, SLOTS)}")
    if torch.distributed.get_world_size() != 4 or not torch.npu.get_device_name().startswith("Ascend910B"):
        raise ValueError("Requires 4 x 910B with TP4/EP4")
    from vllm.config import get_current_vllm_config
    from vllm_ascend.ascend_config import get_ascend_config

    cfg = get_current_vllm_config()
    p = cfg.parallel_config
    if not (
        p.enable_expert_parallel
        and p.tensor_parallel_size == 4
        and p.pipeline_parallel_size == p.data_parallel_size == 1
        and not p.enable_eplb
        and not cfg.speculative_config
        and (cfg.model_config.enforce_eager == (not GRAPH))
        and not get_ascend_config().enable_fused_mc2
    ):
        raise ValueError("P4 requires TP4/EP4 without speculative decoding, EPLB or fused MC2")
    if GRAPH and (
        CHECK
        or cfg.scheduler_config.max_num_seqs != 1
        or cfg.compilation_config.cudagraph_mode.name != "FULL_DECODE_ONLY"
    ):
        raise ValueError("P4 graph requires B1 FULL_DECODE_ONLY, with no extra reference MLP")


def deferred(name):
    if name.startswith("mtp.") or EXPERT.match(name):
        return True
    m = LAYER.match(name)
    return bool(m and int(m[1]) >= COUNT)


def finish_load(model, loaded):
    """Account for parameters only after all native expert loaders have succeeded."""
    done = set()
    for prefix, layer in model.named_modules():
        if not hasattr(layer, "w13_weight") or not hasattr(layer, "w2_weight_scale"):
            continue
        layer.quant_method.process_weights_after_loading(layer)
        if not hasattr(layer, "p4_cache"):
            raise RuntimeError(f"Layer did not use P4 W8A8 adapter: {prefix}")
        done.add(layer.p4_cache.layer)
        loaded.update(f"{prefix}.{key}" for key in MATRICES + SCALES)
    if done != set(range(COUNT)):
        raise RuntimeError(f"Missing or unexpected layers: {sorted(done)}")


def load_native(layer):
    global INDEX
    i = int(re.search(r"layers\.(\d+)\.", layer.layer_name)[1])
    rank = layer.ep_rank
    local = list(range(rank * 64, (rank + 1) * 64))
    if [layer._map_global_expert_id_to_local_expert_id(e) for e in local] != list(range(64)):
        raise ValueError("Non-contiguous EP mapping")
    if INDEX is None:
        INDEX = json.loads((ROOT / "quant_model_weights.safetensors.index.json").read_text())["weight_map"]
    for name in MATRICES:
        p = getattr(layer, name)
        p.data = torch.empty((64, *p.shape[1:]), dtype=p.dtype, device=p.device)
    with ExitStack() as ctx:
        files = {}
        for e in local:
            for sid in ("w1", "w2", "w3"):
                for suffix in ("weight", "weight_scale", "weight_offset"):
                    key = f"layers.{i}.ffn.experts.{e}.{sid}.{suffix}"
                    shard = INDEX[key]
                    if shard not in files:
                        files[shard] = ctx.enter_context(safe_open(ROOT / shard, framework="pt", device="cpu"))
                    tensor = files[shard].get_tensor(key)
                    name = ("w2_" if sid == "w2" else "w13_") + suffix
                    param = getattr(layer, name)
                    ok = param.weight_loader(
                        param,
                        tensor,
                        layer.layer_name + "." + name,
                        shard_id=sid,
                        expert_id=e,
                        return_success=True,
                    )
                    if not ok:
                        raise RuntimeError("Local weight rejected: " + key)
        torch.npu.current_stream().synchronize()
    layer.p4_number = i


def copy(dst, src, n, kind, stream):
    error = acl.rt.memcpy_async(dst, n, src, n, kind, stream.npu_stream)
    if error:
        stream.synchronize()
        raise RuntimeError(f"ACL copy failed {error}, direction {kind}, bytes {n}")


def transfer(dest, di, src, si, kind, stream, rows=1):
    for dp, sp, width in zip(dest, src, W):
        copy(dp + di * width, sp + si * width, rows * width, kind, stream)


def slabs(tensor, rows):
    assert tensor.numel() == rows * sum(W)
    return (tensor.data_ptr(), tensor.data_ptr() + rows * W[0])


def publish(layer):
    global POOL
    native = tuple(getattr(layer, name).data for name in MATRICES)
    for x, width in zip(native, W):
        if (
            torch_npu.get_npu_format(x) != 29
            or x.storage_offset()
            or x.dtype != torch.int8
            or x.numel() != 64 * width
            or x.untyped_storage().nbytes() != x.numel()
        ):
            raise ValueError(f"Unexpected NZ layout: {x.shape}, {torch_npu.get_npu_format(x)}")
    if POOL is None:
        POOL = native
    cache = Cache(layer.p4_number, native)
    layer.p4_cache = cache
    if CHECK and layer.p4_number == 0:
        cache.reference = tuple(torch_npu.npu_format_cast(torch_npu.npu_format_cast(t, 2).clone(), 29) for t in native)
        torch.npu.current_stream().synchronize()
    for name, pooled in zip(MATRICES, POOL):
        getattr(layer, name).data = pooled
    if layer.ep_rank == 0:
        print(
            f"P4 load {layer.p4_number + 1}/{COUNT} {time.monotonic() - INITIAL:.2f}s "
            f"alloc={torch.npu.memory_allocated() / 2**30:.2f}GiB "
            f"peak={torch.npu.max_memory_allocated() / 2**30:.2f}GiB",
            flush=True,
        )


class Cache:
    def __init__(self, layer, native):
        self.layer = layer
        self.gpu = torch.empty(SLOTS * sum(W), device=native[0].device, dtype=torch.int8)
        self.cpu = torch.empty((64 - SLOTS) * sum(W), pin_memory=True, device="cpu", dtype=torch.int8)
        self.g = slabs(self.gpu, SLOTS)
        self.h = slabs(self.cpu, 64 - SLOTS)
        self.pool = tuple(t.data_ptr() for t in POOL)
        self.slot = {i: i for i in range(SLOTS)}
        self.backing = {i: i - SLOTS for i in range(SLOTS, 64)}
        self.hot = [0.0] * 64
        self.valid = True
        self.reference = None
        if GRAPH:
            self.device = native[0].device
            self.host_counts = torch.empty(64, dtype=torch.int64, device="cpu", pin_memory=True)
            self.host_ids = torch.empty(6, dtype=torch.int64, device="cpu", pin_memory=True)
        st = torch.npu.current_stream()
        st.synchronize()
        source = tuple(t.data_ptr() for t in native)
        transfer(self.g, 0, source, 0, 3, st, SLOTS)
        transfer(self.h, 0, source, SLOTS, 2, st, 64 - SLOTS)
        st.synchronize()

    def materialize(self, ids, mode):
        if not self.valid:
            raise RuntimeError("Invalid residency after aborted swap, reload worker")
        st = torch.npu.current_stream()
        full = mode == "pool" or len(ids) > SLOTS
        rows = range(64) if full else ids
        hits = [e for e in rows if e in self.slot]
        misses = [e for e in rows if e not in self.slot]
        replace = not full and mode in ("swap", "heat")
        next_slot, next_backing = self.slot.copy(), self.backing.copy()
        self.valid = False
        try:
            for e in hits:
                transfer(self.pool, e, self.g, self.slot[e], 3, st)
            for e in misses:
                transfer(self.pool, e, self.h, self.backing[e], 1, st)
            if replace and ids:
                victims = [e for e in self.slot if e not in ids]
                victims.sort(key=lambda e: (self.hot[e] if mode == "heat" else 0, self.slot[e]))
                assert len(victims) >= len(misses)
                for e, old in zip(misses, victims):
                    h, s = self.backing[e], self.slot[old]
                    # The old backing row is reusable only after the H2D read.
                    transfer(self.h, h, self.g, s, 2, st)
                    transfer(self.g, s, self.pool, e, 3, st)
                    del next_slot[old], next_backing[e]
                    next_slot[e], next_backing[old] = s, h
            st.synchronize()
        except BaseException:
            st.synchronize()
            raise
        self.slot, self.backing = next_slot, next_backing
        self.valid = True
        if mode == "heat" and ids:
            self.hot = [x * 0.99 + int(j in ids) for j, x in enumerate(self.hot)]
        return len(hits), len(misses), (len(misses) if replace else 0), full


def configure_graph(manager):
    global DMA_STREAM
    if not GRAPH:
        return
    if DMA_STREAM is None:
        DMA_STREAM = torch.npu.Stream(device=manager.device)

    def capture_stream(desc):
        if desc.num_tokens != 1 or desc.num_ubatches != 1:
            raise ValueError(f"Unsupported capture {desc}")
        stream = torch.npu.current_stream(manager.device)
        if stream not in SUBSCRIBED:
            torch.npu._subscribe_report(stream)
            SUBSCRIBED.add(stream)
        return stream

    manager._capture_stream = capture_stream


def shutdown_graph():
    if SUBSCRIBED:
        torch.npu.synchronize()
        for stream in SUBSCRIBED:
            torch.npu._unsubscribe_report(stream)
        SUBSCRIBED.clear()


def decode_counts(counts, kind):
    if kind == 0:
        counts = [v - u for u, v in zip([0] + counts, counts)]
    elif kind != 1:
        raise ValueError("Unknown dispatch count format")
    if len(counts) != 64 or min(counts) < 0:
        raise ValueError(f"Invalid EP counts: {counts[:8]} length={len(counts)}")
    return counts


def graph_callback(args):
    # ACL blocks the graph stream until the callback has completed. A separate
    # stream must execute and fence the copies before the shared GMM pool is used.
    try:
        c, rank, kind = args
        torch.npu.set_device(c.device)
        with torch.inference_mode(), torch.npu.stream(DMA_STREAM):
            step(c, rank, kind, c.host_counts, c.host_ids, True, True)
    except BaseException:
        # torch_npu does not propagate callback exceptions to the replay caller.
        traceback.print_exc()
        os._exit(1)


def before_mlp(fused, dispatch):
    layer = fused.layer
    c = layer.p4_cache
    rank = layer.ep_rank
    if GRAPH and torch.npu.is_current_stream_capturing():
        if DMA_STREAM is None or not SUBSCRIBED:
            raise RuntimeError("Graph stream is not subscribed")
        if dispatch.group_list.numel() != 64 or fused.topk_ids.numel() != 6:
            raise ValueError("Unexpected EP4 graph shape")
        c.host_counts.copy_(dispatch.group_list.reshape(-1).to(torch.int64), non_blocking=True)
        if AUDIT:
            c.host_ids.copy_(fused.topk_ids.reshape(-1).to(torch.int64), non_blocking=True)
        torch.npu._launch_host_func(
            torch.npu.current_stream(c.device), graph_callback, (c, rank, dispatch.group_list_type)
        )
        return
    step(
        c,
        rank,
        dispatch.group_list_type,
        dispatch.group_list,
        fused.topk_ids,
        fused.topk_ids.shape[0] <= 1,
        False,
    )


def step(c, rank, kind, groups, topk, decode, replay):
    global MODE
    if c.layer == 0:
        MODE = (RUN / "mode").read_text().strip()
        if MODE not in ("pool", "static", "swap", "heat"):
            raise ValueError(MODE)
    if len(TRACE) != c.layer:
        raise RuntimeError("P4 layer order mismatch")
    t0 = time.perf_counter_ns()
    counts = decode_counts(groups.cpu().view(-1).tolist(), kind)
    ids = [j for j, n in enumerate(counts) if n > 0]
    t1 = time.perf_counter_ns()
    mode = MODE if decode else "pool"
    hits, loads, writes, full = c.materialize(ids, mode)
    t2 = time.perf_counter_ns()
    audit = []
    if AUDIT and topk.numel() <= 128 * 6:
        audit = [topk.view(-1).cpu().tolist(), ids]
    TRACE.append(
        [
            c.layer,
            mode,
            sum(counts),
            len(ids),
            hits,
            loads,
            writes,
            full,
            round((t1 - t0) / 1e6, 4),
            round((t2 - t1) / 1e6, 4),
            *audit,
            "graph" if replay else "eager",
        ]
    )
    if c.layer == COUNT - 1:
        with (RUN / f"trace{rank}.jsonl").open("a") as f:
            f.write(json.dumps(TRACE) + "\n")
        TRACE.clear()


def snapshot_for_comparison(x):
    """The fused GMM disposes its input. Save the reference input before it runs."""
    if not CHECK or x.layer.p4_cache.reference is None or not TRACE or not TRACE[-1][2]:
        return
    if TRACE[-1][2] > 128:
        return
    from dataclasses import replace

    return replace(
        x,
        hidden_states=x.hidden_states.clone(),
        group_list=x.group_list.clone(),
        dynamic_scale=None if x.dynamic_scale is None else x.dynamic_scale.clone(),
        topk_scales=None if x.topk_scales is None else x.topk_scales.clone(),
    )


def compare_native(x, actual, method, run_mlp):
    """Same dispatch, activation scales and group list. Only weight storage differs."""
    from dataclasses import replace
    from types import SimpleNamespace

    layer = x.layer
    ref = SimpleNamespace(**{n: getattr(layer, n) for n in SCALES})
    ref.w13_weight, ref.w2_weight = layer.p4_cache.reference
    ref.w13_weight_scale_fp32 = layer.w13_weight_scale_fp32
    expected, _ = run_mlp(replace(x, layer=ref), method)
    n = TRACE[-1][2]
    if not torch.equal(expected[:n], actual[:n]):
        raise RuntimeError(f"EP{layer.ep_rank} resident comparison failed on {n} rows")
    with (RUN / f"check{layer.ep_rank}.jsonl").open("a") as f:
        f.write(json.dumps(dict(rows=n, mode=MODE, match=True)) + "\n")
