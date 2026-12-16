# SPDX-License-Identifier: Apache-2.0
from __future__ import annotations

import math
import os
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import replace
from functools import partial, wraps
from itertools import accumulate, takewhile
from threading import Event
from typing import TYPE_CHECKING, cast

import torch
from vllm.config.compilation import CUDAGraphMode
from vllm.forward_context import get_forward_context
from vllm.logger import logger
from vllm.v1.worker.gpu.cudagraph_utils import BatchExecutionDescriptor

from .expert_offload_config import validate_expert_offload_layer
from .expert_offload_utils import ExpertMapBuffer, ExpertWeightView, PreparedExpertTensor
from .expert_weight_transfer import TorchExpertTransfer
from .lrc_policy import LRCExpertCachePolicy

if TYPE_CHECKING:
    from vllm_ascend.distributed.expert_transfer.dspark_expert_pool import DSparkExpertPool
    from vllm_ascend.worker.v2.model_runner import NPUModelRunner

ACL_MEMCPY_DEVICE_TO_HOST = 2
EXPERTS_PER_HOST_CHUNK = 32


class MXFPExpertAdapter:
    """Reuse native MXFP post-processing for bounded expert chunks."""

    tensor_names: tuple[str, ...] = ("w13_weight", "w2_weight", "w13_weight_scale", "w2_weight_scale")
    output_names: tuple[str, ...] = tensor_names

    def __init__(self, layer, quant_scheme):
        self.quant_scheme = quant_scheme
        self.activation = layer.activation

    def load_experts(self, host_store, expert_ids, device) -> dict[str, torch.Tensor]:
        expert_indices = torch.tensor(expert_ids, dtype=torch.long, device="cpu")
        temporary_layer = torch.nn.Module()
        temporary_layer.activation = self.activation
        for name in self.tensor_names:
            # One bounded chunk, never all layers' experts on the NPU.
            checkpoint_tensor = host_store.tensors[name].index_select(0, expert_indices).to(device)
            setattr(temporary_layer, name, torch.nn.Parameter(checkpoint_tensor, requires_grad=False))
        self.quant_scheme.process_weights_after_loading(temporary_layer)
        return {name: getattr(temporary_layer, name).detach() for name in self.output_names}

    def allocate_weights(self, host_store, num_experts, device) -> dict[str, torch.Tensor]:
        """Allocate once through the native scheme using a bounded raw prototype."""
        if not host_store.prepared:
            return self.load_experts(host_store, range(num_experts), device)
        temporary_layer = torch.nn.Module()
        temporary_layer.activation = self.activation
        for name in self.tensor_names:
            prototype = host_store.prototypes[name]
            checkpoint_tensor = prototype.expand(num_experts, *prototype.shape[1:]).contiguous().to(device)
            setattr(temporary_layer, name, torch.nn.Parameter(checkpoint_tensor, requires_grad=False))
        self.quant_scheme.process_weights_after_loading(temporary_layer)
        return {name: getattr(temporary_layer, name).detach() for name in self.output_names}


class W8A8ExpertAdapter:
    """Split raw storage before the iterator writes any expert shards."""

    tensor_names = ("w13_weight", "w2_weight")
    quant_names = ("w13_weight_scale", "w2_weight_scale", "w13_weight_offset", "w2_weight_offset")

    def __init__(self, layer, quant_scheme, slots):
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
            # The native loader indexes by local ID. A zero-stride view directs
            # that single indexed write to its actual backing row, even for
            # interleaved gate/up shards. The Parameter and its metadata stay live.
            original = param.data
            redirect = row >= self.slots and name in self.raw_host
            if redirect:
                param.data = self.raw_host[name][row - self.slots].expand(self.count, -1, -1)
            try:
                success = loader(param, loaded_weight, weight_name, shard_id, expert_id, return_success=True)
            finally:
                if redirect:
                    param.data = original
            if bool(success) != (row >= 0):
                raise ValueError(f"native loader disagrees with EP ownership for {key} in {self.layer_name}")
            if success:
                self.pending.remove(key)
            return success if return_success else None

        return load

    def convert(self, layer):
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
    def row_bytes(tensor, rows):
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

    def allocate(self, tensors, rows, store):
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


class HostExpertStore:
    """Owned checkpoint tensors and prepared physical bytes."""

    def __init__(self, layer, names: tuple[str, ...]):
        self.names = names
        self.num_experts = layer.local_num_experts
        self.tensors: dict[str, torch.Tensor] = {}
        self.prepared: dict[str, PreparedExpertTensor] = {}
        self.prototypes: dict[str, torch.Tensor] = {}

    def copy_from_layer(self, layer, *, pin_memory: bool = True) -> None:
        for name in self.names:
            tensor = getattr(layer, name).detach()
            # Own the CPU bytes independently of the checkpoint mmap.
            self.tensors[name] = tensor.pin_memory() if pin_memory else tensor.clone()

    def allocate_rows(self, name, count, width):
        # Keep pinned allocation rounding bounded even for non-power-of-two capacities.
        chunks = tuple(
            torch.empty(
                (min(EXPERTS_PER_HOST_CHUNK, count - start), width), dtype=torch.uint8, device="cpu", pin_memory=True
            )
            for start in range(0, count, EXPERTS_PER_HOST_CHUNK)
        )
        self.prepared[name] = PreparedExpertTensor(chunks[0], width, chunks[1:])

    def convert_to_native_layout(self, adapter, device) -> None:
        """Convert each expert once, retaining its complete physical storage on CPU.

        Only one conversion bundle is live on the NPU. Physical copies bypass
        ND interpretation of NZ padding and preserve packed scale strides.
        Native tensors must start at their storage base and have a consistent
        physical size across experts; zero-offset layout views are supported.
        Raw checkpoint tensors are retired after the complete layer succeeds.
        """
        import acl  # type: ignore[import-not-found]
        import torch_npu

        prepared: dict[str, PreparedExpertTensor] = {}
        for expert_id in range(self.num_experts):
            expert_weights = adapter.load_experts(self, (expert_id,), device)
            # Loading only: complete format conversion before reading its storage.
            torch.npu.current_stream(device).synchronize()
            for name, tensor in expert_weights.items():
                # Include native padding in weights and packed scale storage.
                # A shifted pointer cannot copy the complete physical allocation.
                if tensor.storage_offset() != 0:
                    raise ValueError(
                        f"expert offload requires zero-offset native tensors; {name} for expert {expert_id} "
                        f"has storage offset {tensor.storage_offset()}"
                    )
                expert_bytes = int(torch_npu.get_storage_size(tensor)) * tensor.element_size()
                if not 0 < expert_bytes <= tensor.untyped_storage().nbytes():
                    raise ValueError(f"invalid native storage size for {name} of expert {expert_id}: {expert_bytes}")
                if expert_id > 0 and expert_bytes != prepared[name].expert_bytes:
                    raise ValueError(f"inconsistent native expert storage size for {name} of expert {expert_id}")
                if expert_id == 0:
                    # The host allocator rounds large pinned allocations up to a
                    # power of two. Splitting 288 experts into 32-expert chunks
                    # avoids reserving space for 512 experts in every GLM layer.
                    host_chunks = tuple(
                        torch.empty(
                            (min(EXPERTS_PER_HOST_CHUNK, self.num_experts - start), expert_bytes),
                            dtype=torch.uint8,
                            device="cpu",
                            pin_memory=True,
                        )
                        for start in range(0, self.num_experts, EXPERTS_PER_HOST_CHUNK)
                    )
                    prepared[name] = PreparedExpertTensor(
                        data=host_chunks[0],
                        expert_bytes=expert_bytes,
                        extra_data=host_chunks[1:],
                    )
                # ACL reads the storage as bytes, never interpreting NZ as ND.
                chunk, row = prepared[name].source_chunk(expert_id)
                error = acl.rt.memcpy(
                    chunk[row].data_ptr(),
                    expert_bytes,
                    tensor.data_ptr(),
                    expert_bytes,
                    ACL_MEMCPY_DEVICE_TO_HOST,
                )
                if error:
                    raise RuntimeError(f"expert preparation device-to-host copy failed: ACL error {error}")
            del tensor, expert_weights
        # A single raw expert is sufficient to allocate a full pool through the
        # exact quantization scheme, including native semantic dtype metadata.
        self.prototypes = {name: tensor[:1].clone() for name, tensor in self.tensors.items()}
        self.prepared = prepared
        self.tensors.clear()


class LayerOffloadBinding:
    """Constructed with its target layer; the runner adopts it after loading."""

    # Internal slot-order control for deterministic eviction comparisons.
    use_lrc = True

    def __init__(
        self,
        layer,
        quant_scheme,
        expert_offload_config,
        *,
        cache_recent_window: int = 32,
        cache_ema_beta: float = 0.9,
        cache_recent_weight: float = 1.0,
        cache_ema_weight: float = 0.5,
        cache_router_weight: float = 0.3,
        cache_age_weight: float = 0.01,
        cache_stats_log_interval: int = 0,
    ) -> None:
        if not isinstance(cache_recent_window, int) or cache_recent_window < 1:
            raise ValueError("cache_recent_window must be a positive integer")
        if not math.isfinite(cache_ema_beta) or not 0.0 <= cache_ema_beta < 1.0:
            raise ValueError("cache_ema_beta must be finite and in [0, 1)")
        for name, value in (
            ("cache_recent_weight", cache_recent_weight),
            ("cache_ema_weight", cache_ema_weight),
            ("cache_router_weight", cache_router_weight),
            ("cache_age_weight", cache_age_weight),
        ):
            if not math.isfinite(value) or value < 0.0:
                raise ValueError(f"{name} must be finite and >= 0")
        if not isinstance(cache_stats_log_interval, int) or cache_stats_log_interval < 0:
            raise ValueError("cache_stats_log_interval must be a non-negative integer")

        validate_expert_offload_layer(expert_offload_config, layer.local_num_experts, layer.top_k)
        if layer.moe_config.is_sequence_parallel or layer.moe_config.has_bias:
            raise ValueError(
                "expert offload has no slot transfer/dispatch support for sequence-parallel or biased experts"
            )
        self.layer_name = layer.layer_name
        self.num_experts = layer.local_num_experts
        self.num_slots = expert_offload_config.num_device_experts
        self.top_k = layer.top_k
        self.device = torch.device(layer.moe_config.device)
        self.ep = getattr(layer.moe_config, "ep_size", 1) > 1
        self.adapter = (
            W8A8ExpertAdapter(layer, quant_scheme, self.num_slots)
            if self.ep
            else MXFPExpertAdapter(layer, quant_scheme)
        )
        if self.ep:
            layer._ep_offload = self
            self.valid = False
            self.host_rows = {i: i - self.num_slots for i in range(self.num_slots, self.num_experts)}
            self.cache_d2h_bytes = self.cache_d2d_bytes = self.graph_calls = 0
        self.host_store = HostExpertStore(layer, self.adapter.tensor_names)
        self.slot_to_expert: tuple[int, ...]
        self.manager: ExpertOffloadManager | None = None
        self._uses_dspark_expert_pool = False
        self.resident: dict[str, torch.Tensor] = {}
        self.mapping: ExpertMapBuffer | None = None
        self.topk_ids_cpu: torch.Tensor
        self.lrc = LRCExpertCachePolicy(
            num_layers=1,
            num_experts=self.num_experts,
            cache_size=self.num_slots,
            topk=self.top_k,
            recent_window=cache_recent_window,
            ema_beta=cache_ema_beta,
            recent_weight=cache_recent_weight,
            ema_weight=cache_ema_weight,
            router_weight=cache_router_weight,
            age_weight=cache_age_weight,
        )
        self.topk_weights_cpu: torch.Tensor | None = None
        self.observation_tokens_cpu: torch.Tensor | None = None
        self.cache_stats_log_interval = cache_stats_log_interval
        self.cache_calls = self.cache_hits = self.cache_misses = self.cache_fallbacks = 0
        self.cache_loads = self.cache_h2d_bytes = 0

    @property
    def dspark_expert_pool(self) -> DSparkExpertPool | None:
        if self._uses_dspark_expert_pool and self.manager is not None:
            return self.manager.dspark_expert_pool
        return None

    def initialize_storage(self, layer) -> None:
        if isinstance(self.adapter, W8A8ExpertAdapter):
            native = self.adapter.convert(layer)
            for name, tensor in native.items():
                width = self.adapter.row_bytes(tensor, self.num_experts)
                self.host_store.allocate_rows(name, len(self.host_rows), width)
            self.resident = self.adapter.allocate(native, self.num_slots, self.host_store)
            TorchExpertTransfer.exchange(
                self.host_store, native, self.resident, (), (), (), self.device, initialize=True
            )
            self.counts_cpu = torch.empty(self.num_experts, dtype=torch.int64, device="cpu", pin_memory=True)
            self.valid = True
        else:
            self._initialize_mxfp(layer)
        # Capturable descriptors bound route entries by the resident capacity.
        self.topk_ids_cpu = torch.empty(
            self.num_slots, dtype=torch.int32, device="cpu", pin_memory=self.device.type == "npu"
        )
        self.observation_tokens_cpu = torch.empty(
            1, dtype=torch.int32, device="cpu", pin_memory=self.device.type == "npu"
        )
        if self.lrc.router_weight:
            self.topk_weights_cpu = torch.empty(
                self.num_slots, dtype=torch.float32, device="cpu", pin_memory=self.device.type == "npu"
            )
        # Preserve Parameter objects and their loader metadata.
        for name, tensor in self.resident.items():
            getattr(layer, name).data = tensor
        self.slot_to_expert = tuple(range(self.num_slots))

    def _initialize_mxfp(self, layer):
        assert isinstance(self.adapter, MXFPExpertAdapter)
        self.host_store.copy_from_layer(layer, pin_memory=self.device.type == "npu")
        self.resident = self.adapter.load_experts(self.host_store, range(self.num_slots), self.device)
        if self.device.type == "npu":
            torch.npu.current_stream(self.device).synchronize()
            self.host_store.convert_to_native_layout(self.adapter, self.device)
        self.mapping = ExpertMapBuffer(self.num_experts, self.device)

    def prepare_dispatched(self, fused, dispatch):
        """Stage native EP counts after dispatch and before either grouped matmul."""
        manager = cast(ExpertOffloadManager, self.manager)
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
            torch.npu._launch_host_func(
                torch.npu.current_stream(self.device), partial(self._update_ep_graph, kind), ids.shape[0]
            )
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

    def _update_ep_graph(self, kind, padded_rows):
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
            if manager.last_binding is self:
                manager.graph_done.set()
        except BaseException:
            # ACL clears callback exceptions. Returning would let GMM read torn weights.
            logger.exception("EP expert transfer failed in %s; terminating worker", self.layer_name)
            os._exit(1)

    def _decode_staged(self, kind, observed):
        end = observed * self.top_k
        ids = self.topk_ids_cpu[:end].view(observed, self.top_k).tolist()
        scores = None
        if self.topk_weights_cpu is not None:
            scores = self.topk_weights_cpu[:end].view(observed, self.top_k).tolist()
        self._decode(kind, ids, scores, full=not observed)

    def _decode(self, kind, ids, scores, *, full):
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

    def _exchange(self, active, *, full):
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

    def prepare(self, layer, topk_ids, topk_weights=None):
        # Loading attaches the manager and creates the map before any forward.
        manager = cast(ExpertOffloadManager, self.manager)
        mapping = cast(ExpertMapBuffer, self.mapping)
        if self.device.type == "npu" and torch.npu.is_current_stream_capturing():
            padding = get_forward_context().is_padding
            if padding is not None:
                padding = padding[: topk_ids.shape[0], None]
                # Real rows form the prefix. Reuse the first row's IDs so padding
                # needs no extra expert loads and still maps to valid slots.
                topk_ids = torch.where(padding, topk_ids[:1], topk_ids)
                topk_weights = topk_weights.masked_fill(padding, 0)
            return (
                ExpertWeightView(layer, self.resident),
                self.prepare_graph(topk_ids, topk_weights),
                topk_weights,
                manager.get_comm(self, layer.moe_config, self.num_slots),
            )
        if not manager.has_prefill:
            # Only resident selection needs routes on the CPU; prefill loads all experts.
            ids_cpu = topk_ids.detach().to(device="cpu", dtype=torch.long)
            selected_expert_ids = set(ids_cpu.reshape(-1).tolist())
            observed = None
            num_tokens = manager.num_observed_tokens
            if num_tokens:
                scores_cpu = None
                if self.lrc.router_weight:
                    if topk_weights is None:
                        raise ValueError("LRC router hotness requires topk_weights")
                    scores_cpu = topk_weights.detach().to(device="cpu", dtype=torch.float32)
                observed = self.lrc.observe(
                    0,
                    ids_cpu[:num_tokens].tolist(),
                    None if scores_cpu is None else scores_cpu[:num_tokens].tolist(),
                )
            if len(selected_expert_ids) <= self.num_slots:
                # The blocking route D2H above also fences the previous use of this host map.
                slot_to_expert, expert_loads = self.plan_expert_loads(selected_expert_ids)
                previous_residents = self.slot_to_expert
                self.load_resident(slot_to_expert, expert_loads)
                self.record_cache_stats(observed, previous_residents, len(expert_loads))
                return (
                    ExpertWeightView(layer, self.resident),
                    mapping.remap(topk_ids),
                    topk_weights,
                    manager.get_comm(self, layer.moe_config, self.num_slots),
                )
        # Prefill and decode batches exceeding resident capacity use all experts.
        full_weights, host_loads = manager.full_pool.load_layer(self)
        if not manager.has_prefill:
            self.record_cache_stats(observed, self.slot_to_expert, host_loads, full_pool=True)
        return (
            ExpertWeightView(layer, full_weights),
            topk_ids,
            topk_weights,
            manager.get_comm(self, layer.moe_config, self.num_experts),
        )

    def plan_expert_loads(self, selected_expert_ids: set[int]) -> tuple[tuple[int, ...], tuple[tuple[int, int], ...]]:
        slot_to_expert = list(self.slot_to_expert)
        missing_expert_ids = sorted(selected_expert_ids - set(slot_to_expert))
        # Keep hits and evict the coldest unneeded resident experts.
        if not self.use_lrc:
            victims = [e for e in slot_to_expert if e not in selected_expert_ids]
        else:
            victims = self.lrc.choose_victims(
                0, dict(enumerate(slot_to_expert)), selected_expert_ids, len(missing_expert_ids)
            )
        expert_to_slot = {expert_id: slot for slot, expert_id in enumerate(slot_to_expert)}
        replaceable_slots = [expert_to_slot[expert_id] for expert_id in victims]
        if len(missing_expert_ids) > len(replaceable_slots):
            raise ValueError("selected experts exceed resident slot capacity")
        expert_loads = tuple(zip(missing_expert_ids, replaceable_slots))
        for expert_id, slot in expert_loads:
            slot_to_expert[slot] = expert_id
        return tuple(slot_to_expert), expert_loads

    def record_cache_stats(self, observed, previous_residents, loads: int, *, full_pool: bool = False) -> None:
        """Count unique actual experts; full-pool calls have separate accounting."""
        if observed is None or self.cache_stats_log_interval == 0:
            return
        self.cache_calls += 1
        if full_pool:
            self.cache_fallbacks += 1
        else:
            hits = len(observed.intersection(previous_residents))
            self.cache_hits += hits
            self.cache_misses += len(observed) - hits
        self.cache_loads += loads
        self.cache_h2d_bytes += loads * sum(item.expert_bytes for item in self.host_store.prepared.values())
        if self.cache_calls % self.cache_stats_log_interval == 0:
            logger.info(
                "[EXPERT-OFFLOAD-CACHE] layer=%s policy=lrc calls=%d policy_step=%d "
                "hits=%d misses=%d fallback_calls=%d loads=%d h2d_bytes=%d",
                self.layer_name,
                self.cache_calls,
                self.lrc.layer_step(0),
                self.cache_hits,
                self.cache_misses,
                self.cache_fallbacks,
                self.cache_loads,
                self.cache_h2d_bytes,
            )

    def load_resident(self, slot_to_expert, expert_loads) -> None:
        """Update slots and their map after every weight/scale copy completes."""
        TorchExpertTransfer.copy_experts(self.adapter, self.host_store, self.resident, expert_loads, self.device)
        self.slot_to_expert = slot_to_expert
        cast(ExpertMapBuffer, self.mapping).update(slot_to_expert)

    @torch.inference_mode()
    def update_graph(self, num_topk_ids) -> None:
        try:
            manager = cast(ExpertOffloadManager, self.manager)
            # Each graph supplies its own fixed length; unused tail entries are stale.
            ids_cpu = self.topk_ids_cpu[:num_topk_ids]
            selected_expert_ids = set(ids_cpu.tolist())
            observed = None
            assert self.observation_tokens_cpu is not None
            # This is a stream-ordered D2H snapshot, never a mutable next-batch scalar.
            num_tokens = int(self.observation_tokens_cpu[0])
            if num_tokens:
                scores_cpu = (
                    self.topk_weights_cpu[:num_topk_ids].reshape(-1, self.top_k)
                    if self.topk_weights_cpu is not None
                    else None
                )
                observed = self.lrc.observe(
                    0,
                    ids_cpu.reshape(-1, self.top_k)[:num_tokens].tolist(),
                    None if scores_cpu is None else scores_cpu[:num_tokens].tolist(),
                )
            slot_to_expert, expert_loads = self.plan_expert_loads(selected_expert_ids)
            previous_residents = self.slot_to_expert
            # Report threads have their own current device/stream state.
            torch.npu.set_device(self.device)
            with torch.npu.stream(manager.graph_load_stream):
                self.load_resident(slot_to_expert, expert_loads)
            self.record_cache_stats(observed, previous_residents, len(expert_loads))
        except Exception:
            # torch_npu reports and clears callback exceptions. Do not let the
            # graph continue with partially overwritten weights and an old map.
            logger.exception("Expert offload graph callback failed for %s; terminating worker", self.layer_name)
            os._exit(1)

    def _stage_routes(self, topk_ids, topk_weights):
        num_topk_ids = topk_ids.numel()
        # Convert on the device so D2H writes directly into pinned storage.
        self.topk_ids_cpu[:num_topk_ids].copy_(topk_ids.reshape(-1).to(self.topk_ids_cpu.dtype), non_blocking=True)
        assert self.observation_tokens_cpu is not None
        assert self.manager is not None
        assert self.manager.observation_tokens is not None
        if self.topk_weights_cpu is not None:
            if topk_weights is None:
                raise ValueError("LRC router hotness requires topk_weights")
            self.topk_weights_cpu[:num_topk_ids].copy_(topk_weights.reshape(-1).to(torch.float32), non_blocking=True)
        # Replay copies the metadata written for this batch on the execution stream.
        self.observation_tokens_cpu.copy_(self.manager.observation_tokens, non_blocking=True)

    def prepare_graph(self, topk_ids, topk_weights=None):
        self._stage_routes(topk_ids, topk_weights)
        torch.npu._launch_host_func(torch.npu.current_stream(self.device), self.update_graph, topk_ids.numel())
        return cast(ExpertMapBuffer, self.mapping).remap(topk_ids)


class FullExpertPool:
    """Reuse two full-layer buffers, prefetching on a separate stream."""

    def __init__(self):
        self.tensors: dict[str, torch.Tensor] = {}
        self.buffers: list[dict[str, torch.Tensor]] = []
        self.owners: list[LayerOffloadBinding | None] = []
        self.bindings: list[LayerOffloadBinding] = []
        self.load_stream = None
        self.compute_stream = None
        self.inflight = False
        self.has_prefill = True
        self.graph_residency_pending = False

    def allocate(self, bindings) -> None:
        self.bindings = list(bindings)
        first_binding, *remaining_bindings = self.bindings
        expert_layout = self._expert_layout(first_binding)
        for binding in remaining_bindings:
            if self._expert_layout(binding) != expert_layout:
                raise ValueError(
                    "expert offload requires identical expert layouts for the shared full pool; "
                    f"{binding.layer_name} differs from {first_binding.layer_name}"
                )
        if isinstance(first_binding.adapter, W8A8ExpertAdapter):
            self.tensors = first_binding.adapter.allocate(
                first_binding.resident, first_binding.num_experts, first_binding.host_store
            )
            self.buffers = [self.tensors]
            self.owners = [None]
            return
        # Allocate in the scheme's native format, including scale strides.
        self.buffers = [
            first_binding.adapter.allocate_weights(
                first_binding.host_store, first_binding.num_experts, first_binding.device
            )
            for _ in range(2)
        ]
        self.tensors = self.buffers[0]
        if first_binding.device.type == "npu":
            self.load_stream = torch.npu.Stream(device=first_binding.device)
        self.owners = [None] * len(self.buffers)

    @staticmethod
    def _expert_layout(binding):
        if binding.device.type == "npu":
            import torch_npu

        return (
            binding.num_experts,
            binding.adapter.quant_scheme.quant_type,
            {
                name: (
                    tuple(tensor.shape[1:]),
                    tuple(tensor.stride()),
                    tensor.dtype,
                    torch_npu.get_npu_format(tensor) if binding.device.type == "npu" else None,
                    binding.host_store.prepared[name].expert_bytes if binding.host_store.prepared else None,
                )
                for name, tensor in binding.resident.items()
            },
        )

    def set_batch_phase(self, has_prefill):
        if not has_prefill:
            # Decode can replace resident bytes that a look-ahead copy still reads.
            self.drain()
        self.has_prefill = has_prefill

    def drain(self):
        if self.inflight:
            assert self.load_stream is not None
            self.load_stream.synchronize()
            self.inflight = False

    def load_layer(self, binding) -> tuple[dict[str, torch.Tensor], int]:
        """Return full weights and the host expert loads submitted for this layer."""
        if binding.device.type == "npu":
            # Join graph callbacks before reading their resident bytes and slot map.
            if binding.manager.graph_streams and self.graph_residency_pending:
                torch.npu.synchronize(binding.device)
                self.graph_residency_pending = False
            compute = torch.npu.current_stream(binding.device)
            if self.compute_stream is not None and self.compute_stream != compute:
                compute.wait_stream(self.compute_stream)
            if self.inflight:
                compute.wait_stream(self.load_stream)
            self.compute_stream = compute

        index = self.bindings.index(binding)
        slot = index % len(self.buffers)
        host_loads = self._load(binding, slot)
        following = index + 1
        if self.load_stream is not None and self.has_prefill and following < len(self.bindings):
            # Snapshot past computation before the caller submits this layer's
            # MoE. Load the next layer into the other buffer concurrently.
            if self.owners[1 - slot] is not self.bindings[following]:
                self.load_stream.wait_stream(self.compute_stream)
                self.inflight = True
                self._load(self.bindings[following], 1 - slot, stream=self.load_stream)
        return self.buffers[slot], host_loads

    def _load(self, binding, slot, *, stream=None) -> int:
        if self.owners[slot] is binding:
            return 0
        resident_ids = set(binding.slot_to_expert)
        host_loads = tuple(
            (expert_id, expert_id) for expert_id in range(binding.num_experts) if expert_id not in resident_ids
        )
        # Invalidate before submission: even a partial transfer destroys the old layer.
        self.owners[slot] = None
        TorchExpertTransfer.copy_experts(
            binding.adapter,
            binding.host_store,
            self.buffers[slot],
            host_loads,
            binding.device,
            resident_weights=binding.resident,
            resident_loads=tuple(enumerate(binding.slot_to_expert)),
            stream=stream,
        )
        self.owners[slot] = binding
        return len(host_loads)


class ExpertOffloadManager:
    """Own expert storage and transfers for serialized MRV2 eager/graph execution."""

    def __init__(self):
        self.bindings: dict[str, LayerOffloadBinding] = {}
        self.dspark_expert_pool: DSparkExpertPool | None = None
        self.full_pool = FullExpertPool()
        self.comm_methods = {}
        self.verify_graph_eligible = True
        self.has_prefill = True
        self.observation_suppressed = False
        self.num_observed_tokens: int = 0
        self.observation_tokens: torch.Tensor | None = None
        self.graph_load_stream: torch.npu.Stream | None = None
        self.graph_streams = set()
        self.ep = False
        self.decode_rows: tuple[int, ...] = ()
        self.last_binding: LayerOffloadBinding | None = None
        self.graph_done: Event

    @property
    def has_prefill(self):
        return self.full_pool.has_prefill

    @has_prefill.setter
    def has_prefill(self, value):
        self.full_pool.set_batch_phase(value)

    @staticmethod
    def _verify_graph_eligible(batch_state, *, num_speculative_tokens: int) -> bool:
        rows = batch_state.num_scheduled_tokens
        drafts = batch_state.num_draft_tokens_np
        verify_width = num_speculative_tokens + 1
        return (
            drafts is not None
            and len(rows) == len(drafts) > 0
            and not any(batch_state.is_prefilling_np)
            and all(count == num_speculative_tokens for count in drafts)
            and all(count == verify_width for count in rows)
        )

    def prepare_batch(self, batch_state) -> None:
        # Dummy batches have no request state and use the full expert pool.
        self.has_prefill = batch_state is None or batch_state.has_prefill
        pool = self.dspark_expert_pool
        if pool is not None:
            # Both real and dummy forwards pass this hook before input staging.
            # Capture preparation may explicitly enable the pool again.
            pool.active = False
        self.verify_graph_eligible = (
            pool is None
            or batch_state is None
            or self._verify_graph_eligible(batch_state, num_speculative_tokens=pool.num_speculative_tokens)
        )

    def prepare_decode_rows(self, batch_state, is_dummy):
        self.decode_rows = ()
        if batch_state is None or is_dummy or self.observation_suppressed:
            return
        ends = accumulate(batch_state.num_scheduled_tokens)
        self.decode_rows = tuple(
            int(end) - 1 for end, prefill in zip(ends, batch_state.is_prefilling_np) if not prefill
        )

    def can_dispatch_graph(self, uniform_token_count: int | None) -> bool:
        return self.dspark_expert_pool is None or uniform_token_count in (None, 1) or self.verify_graph_eligible

    def dispatch_graph(
        self,
        dispatch_fn,
        num_reqs: int,
        num_tokens: int,
        uniform_token_count: int | None,
        num_active_loras: int,
        max_query_len: int | None = None,
        num_ubatches: int = 1,
    ) -> BatchExecutionDescriptor:
        # Pool graphs capture pure verification routing. Recheck the current
        # batch before selecting one, including prefill promoted to decode.
        if (
            self.ep and (self.has_prefill or uniform_token_count != 1 or num_ubatches != 1)
        ) or not self.can_dispatch_graph(uniform_token_count):
            return BatchExecutionDescriptor(
                cg_mode=CUDAGraphMode.NONE,
                num_tokens=num_tokens,
                num_reqs=num_reqs,
                num_active_loras=num_active_loras,
                num_ubatches=num_ubatches,
            )
        return dispatch_fn(
            num_reqs,
            num_tokens,
            uniform_token_count,
            num_active_loras,
            max_query_len=max_query_len,
            num_ubatches=num_ubatches,
        )

    def prepare_inputs(self, input_batch) -> None:
        if self.dspark_expert_pool is not None:
            self.dspark_expert_pool.prepare(input_batch)

    def prepare_capture(self, input_batch) -> None:
        if self.dspark_expert_pool is not None:
            self.dspark_expert_pool.prepare_capture(input_batch)

    def shutdown(self) -> None:
        self.unsubscribe_graph_streams()
        self.dspark_expert_pool = None

    def capture_stream(self, _desc):
        # Use the actual NPU stream rather than torch_cuda_wrapper's CUDA cache.
        stream = torch.npu.current_stream(self.device)
        if stream not in self.graph_streams:
            torch.npu._subscribe_report(stream)
            self.graph_streams.add(stream)
        return stream

    def unsubscribe_graph_streams(self) -> None:
        torch.npu.synchronize()
        for stream in self.graph_streams:
            torch.npu._unsubscribe_report(stream)
        self.graph_streams.clear()

    def _supports_graph_descriptor(self, desc) -> bool:
        """Bound distinct routes by the padded size, including dummy/padding rows."""
        return (
            bool(self.bindings)
            and (not self.ep or (desc.uniform_token_count == 1 and getattr(desc, "num_ubatches", 1) == 1))
            and desc.uniform_token_count is not None
            and desc.uniform_token_count > 0
            and desc.num_tokens % desc.uniform_token_count == 0
            and all(0 < desc.num_tokens * binding.top_k <= binding.num_slots for binding in self.bindings.values())
        )

    def prepare_graph_capture(self, graph_manager, needs_capture) -> None:
        if self.ep or self.dspark_expert_pool is not None:
            dispatch_fn = graph_manager.dispatch
            # Keep the policy local to this target graph manager. Repeated
            # initialization must not add another check to every dispatch.
            if not isinstance(dispatch_fn, partial) or dispatch_fn.func != self.dispatch_graph:
                graph_manager.dispatch = partial(self.dispatch_graph, dispatch_fn)
        # Capture and dispatch must use the same padded descriptor capacity.
        graph_manager._capture_descs = {
            mode: [desc for desc in descs if self._supports_graph_descriptor(desc)]
            for mode, descs in graph_manager._capture_descs.items()
        }
        graph_manager._candidates = {
            key: [desc for desc in descs if self._supports_graph_descriptor(desc)]
            for key, descs in graph_manager._candidates.items()
        }
        # Main also dispatches uniform decode through a request-indexed table.
        # Capacity excludes a suffix; keep the surviving indices unchanged.
        if hasattr(graph_manager, "_decode_descs"):
            graph_manager._decode_descs = {
                key: list(takewhile(self._supports_graph_descriptor, descs))
                for key, descs in graph_manager._decode_descs.items()
            }
        if needs_capture():
            self.device = graph_manager.device
            self.graph_load_stream = torch.npu.Stream(device=graph_manager.device)
            graph_manager._capture_stream = self.capture_stream
            graph_manager.capture = partial(self.capture, graph_manager.capture)
            graph_manager.run_fullgraph = partial(self.run_fullgraph, graph_manager.run_fullgraph)

    def run_fullgraph(self, replay_fn, *args, **kwargs):
        # A prompt tail can replay a decode graph even when has_prefill is True.
        self.full_pool.drain()
        self.full_pool.graph_residency_pending = True
        if not self.ep:
            return replay_fn(*args, **kwargs)
        # MRV2 can enqueue another step immediately. Release the GIL while the
        # last callback finishes before reusing pinned buffers or the slot map.
        self.graph_done.clear()
        result = replay_fn(*args, **kwargs)
        if not self.graph_done.wait(timeout=60):
            raise RuntimeError("timed out waiting for EP expert offload graph callbacks")
        return result

    def capture(self, capture_fn, *args, **kwargs):
        self.prepare_cache_observation(0, has_prefill=False)
        self.full_pool.graph_residency_pending = True
        return capture_fn(*args, **kwargs)

    @contextmanager
    def suppress_cache_observation(self) -> Iterator[None]:
        """Exclude synthetic warmup forwards from LRC routing history."""
        was_suppressed = self.observation_suppressed
        self.observation_suppressed = True
        try:
            yield
        finally:
            self.observation_suppressed = was_suppressed

    def prepare_cache_observation(self, num_observed_tokens: int, *, has_prefill: bool) -> None:
        self.has_prefill = has_prefill
        if self.observation_suppressed:
            num_observed_tokens = 0
        self.num_observed_tokens = num_observed_tokens
        if self.observation_tokens is not None:
            # Device fill is stream ordered and does not reuse asynchronous host inputs.
            self.observation_tokens.fill_(num_observed_tokens)

    def initialize(self, model) -> None:
        self.bindings = {
            binding.layer_name: binding
            for layer in model.modules()
            if (binding := getattr(layer, "_expert_offload_binding", None)) is not None
        }
        if not self.bindings:
            raise ValueError("expert offload is enabled but found no layers with expert offload bindings")
        for binding in self.bindings.values():
            binding.manager = self
        self.full_pool.allocate(self.bindings.values())
        self.ep = next(iter(self.bindings.values())).ep
        if self.ep:
            self.graph_done = Event()
            self.last_binding = next(reversed(self.bindings.values()))
            for layer in model.modules():
                if getattr(layer, "_ep_offload", None) is not None:
                    for name, tensor in self.full_pool.tensors.items():
                        getattr(layer, name).data = tensor
        device = next(iter(self.bindings.values())).device
        self.observation_tokens = torch.zeros(1, dtype=torch.int32, device=device)

    def initialize_dspark_expert_pool(self, runner: NPUModelRunner) -> None:
        """Allocate one optional pool inside the offload loading-memory window."""
        self.dspark_expert_pool = None
        for binding in self.bindings.values():
            binding._uses_dspark_expert_pool = False
        offload_config = runner.ascend_config.expert_offload_config
        protected_positions = offload_config.protected_positions
        suffix_experts = offload_config.suffix_experts
        if protected_positions is None and suffix_experts is None:
            return

        # Import only for enabled pools; router compatibility imports MoE code.
        from vllm_ascend.distributed.expert_transfer.dspark_expert_pool import DSparkExpertPool, supports_router

        layers = [
            layer
            for layer in runner.model.modules()
            if getattr(layer, "_expert_offload_binding", None) is not None and supports_router(layer)
        ]
        if not layers:
            raise ValueError("dspark_expert_pool found no supported target routed expert layer")
        assert protected_positions is not None and suffix_experts is not None
        assert runner.speculative_config is not None and runner.speculative_config.num_speculative_tokens is not None
        assert offload_config.num_device_experts is not None
        self.dspark_expert_pool = DSparkExpertPool(
            runner.device,
            runner.max_num_tokens,
            protected_positions,
            suffix_experts,
            num_speculative_tokens=runner.speculative_config.num_speculative_tokens,
            num_device_experts=offload_config.num_device_experts,
        )
        for layer in layers:
            binding = layer._expert_offload_binding
            binding._uses_dspark_expert_pool = True
            layer.router._expert_pool_binding = binding

    def get_comm(self, binding, moe_config, num_physical_experts):
        # Lazy import avoids an initialization cycle with quantization and routed experts.
        from vllm_ascend.ops.fused_moe.moe_comm_method import AllGatherCommImpl

        comm_key = (binding.layer_name, num_physical_experts)
        if comm_key not in self.comm_methods:
            execution_moe_config = replace(
                moe_config, num_experts=num_physical_experts, num_local_experts=num_physical_experts
            )
            self.comm_methods[comm_key] = AllGatherCommImpl(execution_moe_config)
        return self.comm_methods[comm_key]


def initialize_expert_offload(runner: NPUModelRunner) -> None:
    """Attach the manager and account for the shared pool after native loading."""
    expert_offload_manager = ExpertOffloadManager()
    memory_allocated_before = torch.npu.memory_allocated(runner.device)
    expert_offload_manager.initialize(runner.model)
    expert_offload_manager.initialize_dspark_expert_pool(runner)
    runner.model._expert_offload_manager = expert_offload_manager
    # The shared pool is allocated after the parent's loading profiler.
    runner.model_memory_usage += torch.npu.memory_allocated(runner.device) - memory_allocated_before
