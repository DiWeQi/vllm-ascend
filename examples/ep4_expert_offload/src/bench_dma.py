"""Four simultaneous A2 transfers and raw NZ round trip on actual Flash weights."""

import json
import os
import statistics
import time
from pathlib import Path

import torch  # isort: skip
import torch_npu  # isort: skip
import torch.distributed as dist  # isort: skip
import acl
from safetensors import safe_open

rank = int(os.environ["LOCAL_RANK"])
world = int(os.environ["WORLD_SIZE"])
torch.npu.set_device(rank)
torch.npu.config.allow_internal_format = True
dist.init_process_group("hccl")
base = Path(os.environ["P4_MODEL"])
idx = json.loads((base / "quant_model_weights.safetensors.index.json").read_text())["weight_map"]


def read(name):
    key = f"layers.0.ffn.experts.{rank * (256 // world)}.{name}.weight"
    with safe_open(base / idx[key], framework="pt") as handle:
        return handle.get_tensor(key)


def layout(w):
    return torch_npu.npu_format_cast(w.npu().T.contiguous().unsqueeze(0), 29)


w13 = torch.cat([read("w1"), read("w3")])
w2 = read("w2")
source = (layout(w13), layout(w2))
total = sum(w.numel() for w in source)
host = torch.empty(8 * total, device="cpu", dtype=torch.int8, pin_memory=True)
dev = torch.empty(8 * total, device="npu", dtype=torch.int8)
tmp = torch.empty_like(dev)
target = (layout(torch.zeros_like(w13)), layout(torch.zeros_like(w2)))
stream = torch.npu.current_stream()


def copy(dst, src, size, direction):
    err = acl.rt.memcpy_async(dst, size, src, size, direction, stream.npu_stream)
    if err:
        raise RuntimeError(f"memcpy {direction} failed {err}")


def check():
    offset = 0
    for w, out in zip(source, target):
        assert torch_npu.get_npu_format(w) == 29
        assert w.untyped_storage().nbytes() == w.numel()
        copy(host.data_ptr() + offset, w.data_ptr(), w.numel(), 2)
        copy(out.data_ptr(), host.data_ptr() + offset, w.numel(), 1)
        offset += w.numel()
    stream.synchronize()
    for x, w in zip(target, [w13, w2]):
        assert torch.equal(torch_npu.npu_format_cast(x, 2).cpu()[0].T, w)


check()
dev.fill_(9)
host[total:].fill_(17)
stream.synchronize()
report = {
    "rank": rank,
    "format": torch_npu.get_npu_format(source[0]),
    "roundtrip": True,
    "device": torch.npu.get_device_name(rank),
    "bytes_per_expert": total,
    "bench": {},
}
for n in (1, 4, 8):
    for op in ("H2D", "D2H", "D2D", "exchange"):
        times = []
        for iteration in range(36):
            dist.barrier()
            stream.synchronize()
            start = time.perf_counter_ns()
            for i in range(n):
                a, b, c = [p.data_ptr() + i * total for p in (dev, host, tmp)]
                if op in ("H2D", "exchange"):
                    copy(a, b, total, 1)
                if op in ("D2H", "exchange"):
                    copy(b, c, total, 2)
                if op == "D2D":
                    copy(c, a, total, 3)
            stream.synchronize()
            times.append((time.perf_counter_ns() - start) / 1e6)
        times = times[6:]
        med = statistics.median(times)
        report["bench"][f"{op}_{n}"] = dict(
            p50_ms=med, p95_ms=sorted(times)[28], GBs_per_direction=n * total / 1e6 / med, ms=times
        )
        if rank == 0:
            print(op, n, round(med, 3), "ms", flush=True)
Path(f"runs/dma_{rank}.json").write_text(json.dumps(report))
dist.destroy_process_group()
