# SPDX-License-Identifier: Apache-2.0
"""One A2 exercises a local EP shard. Full-model offload requires multiple devices."""

from types import SimpleNamespace

import acl  # type: ignore[import-not-found]
import pytest
import torch
import torch_npu

from vllm_ascend.ascend_config import ExpertOffloadConfig
from vllm_ascend.device.hardware_profile import HardwareCapability, get_current_hardware_profile
from vllm_ascend.distributed.expert_transfer.ep_offload import EPLayerOffloadBinding, W8A8ExpertAdapter
from vllm_ascend.distributed.expert_transfer.expert_offload_manager import ExpertOffloadManager
from vllm_ascend.quantization.quant_type import QuantType
from vllm_ascend.utils import ACL_FORMAT_FRACTAL_NZ

pytestmark = pytest.mark.skipif(
    not get_current_hardware_profile().supports(HardwareCapability.W8A8_EP_OFFLOAD),
    reason="W8A8 expert offload requires Ascend A2",
)


def _physical_row(tensor, row, width):
    result = torch.empty(width, device="cpu", dtype=torch.uint8, pin_memory=True)
    assert acl.rt.memcpy(result.data_ptr(), width, tensor.data_ptr() + row * width, width, 2) == 0
    return result


@torch.inference_mode()
def test_w8a8_ep_replay():
    """Round-trip both NZ matrices through host rows and compare both grouped GEMMs."""
    previous = torch_npu._C._npu_getOption("ALLOW_INTERNAL_FORMAT")
    torch.npu.config.allow_internal_format = True
    try:
        _check_w8a8_ep_replay()
    finally:
        torch.npu.config.allow_internal_format = previous in (b"enable", "enable")


def _check_w8a8_ep_replay():
    """Keep full NZ weights for reference while the graph reuses fixed slot addresses."""
    torch.npu.set_device(0)
    device = torch.device("npu:0")
    count, width = 8, 256
    generator = torch.Generator().manual_seed(13)
    layer = torch.nn.Module()
    layer.layer_name, layer.top_k, layer.local_num_experts = "local", 2, count
    layer.moe_config = SimpleNamespace(
        ep_rank=0, ep_size=2, num_experts=2 * count, device=device, is_sequence_parallel=False, has_bias=False
    )
    layer.ascend_expert_map = torch.tensor(list(range(count)) + [-1] * count)
    reference = {}

    def load(param, weight, name, shard, expert, return_success):
        target = param.data[expert]
        if shard != "w2":
            target = target.chunk(2)[int(shard == "w3")]
        target.copy_(weight)
        return True

    def convert(module):
        for name in W8A8ExpertAdapter.tensor_names:
            param = getattr(module, name)
            param.data = torch_npu.npu_format_cast(param.data.transpose(1, 2).contiguous(), ACL_FORMAT_FRACTAL_NZ)
            assert torch_npu.get_npu_format(param) == ACL_FORMAT_FRACTAL_NZ
            reference[name] = param.detach()

    for name in W8A8ExpertAdapter.tensor_names + W8A8ExpertAdapter.quant_names:
        matrix = name in W8A8ExpertAdapter.tensor_names
        shape = (count, width * 2 if name.startswith("w13") else width, width if matrix else 1)
        param = torch.nn.Parameter(torch.empty(shape, dtype=torch.int8 if matrix else torch.bfloat16), False)
        param.weight_loader = load
        layer.register_parameter(name, param)
    scheme = SimpleNamespace(quant_type=QuantType.W8A8, process_weights_after_loading=convert)
    binding = EPLayerOffloadBinding(layer, scheme, ExpertOffloadConfig(enabled=True, num_device_experts=4))
    layer._expert_offload_binding = binding
    for name, row, shard in sorted(binding.adapter.pending):
        param = getattr(layer, name)
        rows = width
        if name in W8A8ExpertAdapter.tensor_names:
            value = torch.randint(-8, 8, (rows, width), dtype=torch.int8, generator=generator)
        else:
            value = torch.full((rows, 1), (row + 1) / 512 if name.endswith("scale") else 0, dtype=torch.bfloat16)
        assert param.weight_loader(param, value, name, shard, row, True)
    binding.initialize_storage(layer)
    manager = ExpertOffloadManager()
    manager.initialize(layer)
    manager.device = device
    manager.graph_load_stream = torch.npu.Stream(device=device)
    manager.prepare_cache_observation(0, has_prefill=False)
    counts = torch.zeros(count, device=device, dtype=torch.int64)
    ids = torch.zeros((2, 2), device=device, dtype=torch.int32)
    dispatch = SimpleNamespace(group_list=counts, group_list_type=1)
    x = torch.randn((4, width), generator=generator, dtype=torch.bfloat16).to(device)
    scales = [getattr(layer, name + "_scale").view(count, -1) for name in reference]

    def forward(weights, rows):
        outputs = []
        activation = x[: 2 * rows]
        for name, scale in zip(reference, scales):
            q, s = torch_npu.npu_dynamic_quant(activation)
            out = torch_npu.npu_grouped_matmul(
                x=[q],
                weight=[weights[name]],
                scale=[scale],
                per_token_scale=[s],
                split_item=2,
                group_type=0,
                group_list=counts,
                group_list_type=1,
                output_dtype=torch.bfloat16,
            )[0]
            outputs.append(out)
            if name == "w13_weight":
                activation = torch_npu.npu_swiglu(out, dim=-1)
        return outputs

    def addresses():
        return [
            x.data_ptr()
            for x in (*binding.resident.values(), *manager.full_pool.tensors.values(), binding.counts_cpu, *scales)
        ]

    fixed = addresses()
    stream = torch.npu.Stream(device=device)
    torch.npu.synchronize()
    try:
        with torch.npu.stream(stream):
            graphs = {}
            for rows in (1, 2):
                fused = SimpleNamespace(topk_ids=ids[:rows], topk_weights=torch.ones((rows, 2), device=device))
                ids[:rows].copy_(torch.arange(rows * 2, dtype=torch.int32).view(rows, 2))
                counts[: rows * 2].fill_(1)
                forward(reference, rows)
                stream.synchronize()
                manager.capture_stream(None)
                graph = torch.npu.NPUGraph()
                with torch.npu.graph(graph, stream=stream):
                    binding.prepare_dispatched(fused, dispatch)
                    actual = forward(manager.full_pool.tensors, rows)
                graphs[rows] = graph, actual, fused

            # Switch shapes without recapturing. A padded B2 replay observes one real row.
            cases = (
                ((0, 1), 1),
                ((0, 7), 1),
                ((0, 1, 2, 3), 2),
                ((2, 3, 4, 5), 2),
                ((2, 3, 4, 5), 2),
                ((0, 1, 6, 7), 1),
                ((0, 1), 1),
            )
            steps = 0
            for routes, observed in cases:
                rows = len(routes) // 2
                graph, actual, fused = graphs[rows]
                ids[:rows].copy_(torch.tensor(routes, dtype=torch.int32).view(rows, 2))
                counts.copy_(torch.tensor([int(i in routes) for i in range(count)]))
                before = binding.cache_d2h_bytes
                misses = len(set(routes) - set(binding.slot_to_expert))
                manager.prepare_cache_observation(observed, has_prefill=False)
                manager.run_fullgraph(graph.replay)
                expected = forward(reference, rows)
                stream.synchronize()
                steps += observed
                assert binding.lrc.layer_step(0) == steps
                assert addresses() == fixed
                assert binding.cache_d2h_bytes - before == misses * sum(
                    p.expert_bytes for p in binding.host_store.prepared.values()
                )
                for name, weight in reference.items():
                    size = binding.host_store.prepared[name].expert_bytes
                    for e in routes:
                        assert torch.equal(
                            _physical_row(weight, e, size), _physical_row(manager.full_pool.tensors[name], e, size)
                        )
                for lhs, rhs in zip(actual, expected):
                    torch.testing.assert_close(lhs, rhs, rtol=0, atol=0)
            assert binding.graph_calls == len(cases)
    finally:
        manager.shutdown()
    assert not manager.graph_streams
