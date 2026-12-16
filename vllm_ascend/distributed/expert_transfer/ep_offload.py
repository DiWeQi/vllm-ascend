# SPDX-License-Identifier: Apache-2.0
"""Native EP ownership and post-dispatch W8A8 expert offload."""

from __future__ import annotations

import os
from copy import copy
from dataclasses import dataclass
from functools import wraps
from typing import cast

import torch
from vllm.logger import logger

from .expert_offload_manager import ExpertOffloadManager, LayerOffloadBinding
from .expert_weight_transfer import TorchExpertTransfer


class W8A8ExpertAdapter:
    """Split raw storage before the iterator writes any expert shards."""

    tensor_names = ("w13_weight", "w2_weight")
    quant_names = ("w13_weight_scale", "w2_weight_scale", "w13_weight_offset", "w2_weight_offset")

    def __init__(self, layer, quant_scheme, slots: int) -> None:
        self.quant_scheme = quant_scheme
        self.slots = slots
        self.device = torch.device(layer.moe_config.device)
        self.count = layer.local_num_experts
        self.layer_name = layer.layer_name
        self.raw_host: dict[str, torch.Tensor] = {}
        self.pending: set[tuple[str, int, str]] = set()
        mapping = layer.ascend_expert_map
        if mapping is None or mapping.ndim != 1 or mapping.numel() != layer.moe_config.num_experts:
            raise ValueError(f"{self.layer_name} requires the native global-to-local EP map")
        self.mapping = tuple(mapping.tolist())
        # AllGather dispatch counts a contiguous interval in increasing global order.
        local = [i for i, row in enumerate(self.mapping) if row != -1]
        if (
            len(local) != self.count
            or len(self.mapping) != self.count * layer.moe_config.ep_size
            or local[0] != self.count * layer.moe_config.ep_rank
            or local != list(range(local[0], local[0] + self.count))
            or [self.mapping[i] for i in local] != list(range(self.count))
        ):
            raise ValueError(f"{self.layer_name} EP map does not match native AllGather dispatch order")
        for name in self.tensor_names + self.quant_names:
            param = getattr(layer, name)
            if param.ndim != 3 or param.shape[0] != self.count:
                raise ValueError(f"invalid W8A8 expert tensor {name} in {self.layer_name}")
            if name in self.tensor_names:
                if param.dtype != torch.int8:
                    raise ValueError(f"{name} must be INT8")
                # Drop the untouched CPU allocation from native creation immediately.
                shape = param.shape[1:]
                self.raw_host[name] = torch.empty((self.count - slots, *shape), device="cpu", dtype=param.dtype)
                param.data = torch.empty((slots, *shape), device=self.device, dtype=param.dtype)
            elif not param.is_floating_point() or param.shape[-1] != 1:
                raise ValueError(f"{name} requires per-channel W8A8 quantization")
            shards = ("w1", "w3") if name.startswith("w13_") else ("w2",)
            self.pending.update((name, row, shard) for row in range(self.count) for shard in shards)
            param.weight_loader = self._track_loader(name, param.weight_loader)

    def _track_loader(self, name, loader):
        @wraps(loader)
        def load(param, loaded_weight, weight_name, shard_id, expert_id, return_success=False):
            if not 0 <= expert_id < len(self.mapping):
                raise ValueError(f"invalid global expert {expert_id} in {self.layer_name}")
            row = self.mapping[expert_id]
            key = (name, row, shard_id)
            if row >= 0 and (key not in self.pending or loaded_weight.ndim > 2):
                raise ValueError(f"unexpected or duplicate expert shard {key} in {self.layer_name}")
            if row >= self.slots and name in self.raw_host:
                # The native loader indexes one local row. Preserve loader
                # metadata on a private view without redirecting the live slot
                # Parameter, including when a nested load raises.
                param = copy(param)
                param.data = self.raw_host[name][row - self.slots].expand(self.count, -1, -1)
            success = loader(param, loaded_weight, weight_name, shard_id, expert_id, return_success=True)
            if bool(success) != (row >= 0):
                raise ValueError(f"native loader disagrees with EP ownership for {key} in {self.layer_name}")
            if success:
                self.pending.remove(key)
            return success if return_success else None

        return load

    def convert(self, layer) -> dict[str, torch.Tensor]:
        if self.pending:
            raise ValueError(f"incomplete W8A8 expert checkpoint for {self.layer_name}, missing {min(self.pending)}")
        for name in self.tensor_names + self.quant_names:
            param = getattr(layer, name)
            param.weight_loader = param.weight_loader.__wrapped__
            if name in self.raw_host:
                raw = torch.empty((self.count, *param.shape[1:]), dtype=param.dtype, device=self.device)
                raw[: self.slots].copy_(param.data)
                raw[self.slots :].copy_(self.raw_host.pop(name))
                param.data = raw
            else:
                param.data = param.data.to(self.device)
        self.quant_scheme.process_weights_after_loading(layer)
        return {name: getattr(layer, name).detach() for name in self.tensor_names}

    @staticmethod
    def row_bytes(tensor: torch.Tensor, rows: int) -> int:
        import torch_npu

        from vllm_ascend.utils import ACL_FORMAT_FRACTAL_NZ

        size = int(torch_npu.get_storage_size(tensor)) * tensor.element_size()
        if (
            tensor.ndim != 3
            or tensor.shape[0] != rows
            or tensor.dtype != torch.int8
            or tensor.storage_offset()
            or torch_npu.get_npu_format(tensor) != ACL_FORMAT_FRACTAL_NZ
            or not tensor.numel() <= size <= tensor.untyped_storage().nbytes()
            or size % rows
        ):
            raise ValueError("expected zero-offset W8A8 NZ weights with uniform physical expert rows")
        return size // rows

    def allocate(self, tensors, rows: int, store) -> dict[str, torch.Tensor]:
        import torch_npu

        result = {}
        for name, tensor in tensors.items():
            target = torch_npu.empty_with_format(
                size=(rows, *tensor.shape[1:]),
                dtype=tensor.dtype,
                layout=tensor.layout,
                device=tensor.device,
                acl_format=int(torch_npu.get_npu_format(tensor)),
            )
            if self.row_bytes(target, rows) != store.prepared[name].expert_bytes or target.stride() != tensor.stride():
                raise ValueError(f"incompatible physical expert stride for {self.layer_name}.{name}")
            result[name] = target
        return result


@dataclass
class _EPGraphCallback:
    """Only the last node captured on this graph's execution stream signals completion."""

    binding: EPLayerOffloadBinding
    kind: int
    last: bool = True

    def __call__(self, padded_rows: int) -> None:
        self.binding._update_ep_graph(self.kind, padded_rows, self.last)


class EPLayerOffloadBinding(LayerOffloadBinding):
    """Keep one authoritative copy of each local expert, on the host or in a slot."""

    ep = True

    def _create_adapter(self, layer, quant_scheme):
        return W8A8ExpertAdapter(layer, quant_scheme, self.num_slots)

    def _initialize_weights(self, layer) -> None:
        self.valid = False
        self.host_rows = {i: i - self.num_slots for i in range(self.num_slots, self.num_experts)}
        self.cache_d2h_bytes = self.cache_d2d_bytes = self.graph_calls = 0
        native = self.adapter.convert(layer)
        for name, tensor in native.items():
            width = self.adapter.row_bytes(tensor, self.num_experts)
            self.host_store.prepared[name] = self.host_store.allocate_rows(len(self.host_rows), width)
        self.resident = self.adapter.allocate(native, self.num_slots, self.host_store)
        TorchExpertTransfer.exchange(self.host_store, native, self.resident, (), (), (), self.device, initialize=True)
        self.counts_cpu = torch.empty(self.num_experts, dtype=torch.int64, device="cpu", pin_memory=True)
        self.valid = True

    def prepare_dispatched(self, fused, dispatch) -> None:
        """Stage native EP counts after dispatch and before either grouped matmul."""
        manager = cast(ExpertOffloadManager, self.manager)
        if manager.graph_failed:
            raise RuntimeError("EP graph replay failed, reload the worker")
        counts = dispatch.group_list
        kind = dispatch.group_list_type
        if counts.numel() != self.num_experts or kind not in (0, 1):
            raise ValueError(f"unsupported EP group list in {self.layer_name}")
        capturing = torch.npu.is_current_stream_capturing()
        ids, weights = fused.topk_ids, fused.topk_weights
        if capturing:
            if ids.ndim != 2 or ids.shape[1] != self.top_k or not 0 < ids.numel() <= self.num_slots:
                raise ValueError(f"invalid padded EP graph routes in {self.layer_name}")
            if manager.graph_load_stream is None:
                raise RuntimeError("EP graph capture requires a load stream")
            self.counts_cpu.copy_(counts.reshape(-1).to(torch.int64), non_blocking=True)
            self._stage_routes(ids, weights)
            # Capture order can differ from module registration, even between
            # descriptors. Each invocation owns a distinct callback object.
            if manager.graph_tail is not None:
                manager.graph_tail.last = False
            manager.graph_tail = _EPGraphCallback(self, kind)
            torch.npu._launch_host_func(torch.npu.current_stream(self.device), manager.graph_tail, ids.shape[0])
            return

        rows = manager.decode_rows
        if not rows:
            self._exchange(set(), full=True)
            return
        self.counts_cpu.copy_(counts.reshape(-1).to(torch.int64), non_blocking=True)
        if rows == (0,) and ids.shape[0] == 1:
            self.topk_ids_cpu[: self.top_k].copy_(ids[0].to(torch.int32), non_blocking=True)
            if self.topk_weights_cpu is not None:
                self.topk_weights_cpu[: self.top_k].copy_(weights[0].float(), non_blocking=True)
            torch.npu.current_stream(self.device).synchronize()
            self._decode_staged(kind, 1)
            return
        # Uncaptured batches may exceed the fixed route buffer. Select only
        # real decode rows, retaining their order across mixed prompt chunks.
        selected = list(rows)
        route_ids = ids[selected].cpu().tolist()
        scores = weights[selected].float().cpu().tolist()
        self._decode(kind, route_ids, scores, full=manager.has_prefill)

    def _update_ep_graph(self, kind: int, padded_rows: int, last: bool) -> None:
        try:
            manager = cast(ExpertOffloadManager, self.manager)
            torch.npu.set_device(self.device)
            assert self.observation_tokens_cpu is not None
            with torch.inference_mode(), torch.npu.stream(manager.graph_load_stream):
                # The graph owns its padded shape. Only the stream-ordered prefix
                # belongs to real requests, even if the next batch is queued.
                observed = int(self.observation_tokens_cpu[0])
                if not 0 <= observed <= padded_rows:
                    raise RuntimeError(f"invalid EP graph observation count in {self.layer_name}")
                self._decode_staged(kind, observed)
                self.graph_calls += int(observed > 0)
            if last:
                manager.graph_done.set()
        except BaseException:
            # ACL clears callback exceptions. Returning would let GMM read torn weights.
            logger.exception("EP expert transfer failed in %s; terminating worker", self.layer_name)
            os._exit(1)

    def _decode_staged(self, kind: int, observed: int) -> None:
        end = observed * self.top_k
        ids = self.topk_ids_cpu[:end].view(observed, self.top_k).tolist()
        scores = None
        if self.topk_weights_cpu is not None:
            scores = self.topk_weights_cpu[:end].view(observed, self.top_k).tolist()
        self._decode(kind, ids, scores, full=not observed)

    def _decode(self, kind: int, ids, scores, *, full: bool) -> None:
        assert isinstance(self.adapter, W8A8ExpertAdapter)
        counts = self.counts_cpu.tolist()
        if kind == 0:
            counts = [end - start for start, end in zip([0] + counts, counts)]
        if any(n < 0 for n in counts):
            raise ValueError("invalid local expert counts")
        active = {i for i, n in enumerate(counts) if n}
        if ids:
            mapping = self.adapter.mapping
            routes = [[mapping[e] if 0 <= e < len(mapping) else -1 for e in row] for row in ids]
            observed = self.lrc.observe(0, routes, scores)
            if not observed.issubset(active):
                raise RuntimeError("EP dispatch omitted a routed local expert")
        self._exchange(active, full=full or len(active) > self.num_slots)

    def _exchange(self, active: set[int], *, full: bool) -> None:
        if not self.valid:
            raise RuntimeError(f"invalid expert storage for {self.layer_name}; reload the worker")
        manager = cast(ExpertOffloadManager, self.manager)
        previous = self.slot_to_expert
        rows = self.host_rows
        selected = range(self.num_experts) if full else sorted(active)
        hits = [(slot, e) for slot, e in enumerate(previous) if full or e in active]
        misses = [(rows[e], e) for e in selected if e in rows]
        updated, plan = (previous, ()) if full else self.plan_expert_loads(active)
        evictions = [(rows[e], slot, e) for e, slot in plan]
        self.valid = False
        TorchExpertTransfer.exchange(
            self.host_store, manager.full_pool.tensors, self.resident, misses, hits, evictions, self.device
        )
        for row, slot, expert in evictions:
            del rows[expert]
            rows[previous[slot]] = row
        self.slot_to_expert = updated
        self.valid = True
        width = sum(t.expert_bytes for t in self.host_store.prepared.values())
        self.cache_calls += 1
        self.cache_hits += len(active.intersection(previous))
        self.cache_misses += len(active.difference(previous))
        self.cache_fallbacks += int(len(active) > self.num_slots and not manager.has_prefill)
        self.cache_h2d_bytes += len(misses) * width
        self.cache_d2h_bytes += len(evictions) * width
        self.cache_d2d_bytes += (len(hits) + len(evictions)) * width
