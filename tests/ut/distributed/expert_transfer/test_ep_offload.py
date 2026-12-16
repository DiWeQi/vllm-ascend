# SPDX-License-Identifier: Apache-2.0
"""Exercise EP ownership and native byte copies without a device."""

import sys
import unittest
from collections.abc import Callable
from types import SimpleNamespace
from unittest.mock import Mock, patch

import pytest
import torch
from vllm.config.compilation import CUDAGraphMode
from vllm.v1.worker.gpu.cudagraph_utils import BatchExecutionDescriptor, CudaGraphManager

from vllm_ascend.ascend_config import ExpertOffloadConfig
from vllm_ascend.distributed.expert_transfer.ep_offload import EPLayerOffloadBinding, W8A8ExpertAdapter
from vllm_ascend.distributed.expert_transfer.expert_offload_manager import ExpertOffloadManager
from vllm_ascend.quantization.quant_type import QuantType


class TestEpOffload(unittest.TestCase):
    @pytest.fixture(autouse=True)
    def runtime(self, native_runtime, monkeypatch):
        self.rt = native_runtime
        self.rt.npu.is_current_stream_capturing = lambda: False
        monkeypatch.setattr(
            sys.modules["torch_npu"],
            "empty_with_format",
            lambda size, dtype, **kw: torch.empty(size, dtype=dtype),
            raising=False,
        )

    def layer(self, n=5, width=4, k=2, slots=2, mapping=None):
        layer = torch.nn.Module()
        layer.layer_name, layer.local_num_experts, layer.top_k = "experts", n, k
        layer.moe_config = SimpleNamespace(
            num_experts=n * 2, ep_size=2, ep_rank=1, device="cpu", is_sequence_parallel=False, has_bias=False
        )
        layer.ascend_expert_map = torch.tensor(mapping if mapping is not None else [-1] * n + list(range(n)))

        def loader(param, weight, name, shard_id, expert_id, return_success):
            row = int(layer.ascend_expert_map[expert_id])
            if row < 0:
                return False
            target = param.data[row]
            if shard_id != "w2":
                target = target.chunk(2)[int(shard_id == "w3")]
            target.copy_(weight)
            return True

        for name in W8A8ExpertAdapter.tensor_names + W8A8ExpertAdapter.quant_names:
            matrix = name in W8A8ExpertAdapter.tensor_names
            shape = (n, width * (2 if name.startswith("w13") else 1), width if matrix else 1)
            param = torch.nn.Parameter(torch.empty(shape, dtype=torch.int8 if matrix else torch.float32), False)
            param.weight_loader = loader
            layer.register_parameter(name, param)
        scheme = SimpleNamespace(quant_type=QuantType.W8A8, process_weights_after_loading=Mock())
        binding = EPLayerOffloadBinding(layer, scheme, ExpertOffloadConfig(enabled=True, num_device_experts=slots))
        layer._expert_offload_binding = binding
        return layer, binding, loader

    def load(self, **kw):
        layer, b, loader = self.layer(**kw)
        params = dict(layer.named_parameters())
        n = b.num_experts
        for name, row, shard in sorted(b.adapter.pending, key=lambda x: (x[2], -x[1])):
            param = params[name]
            value = row + (10 if shard == "w3" else 0)
            weight = torch.full_like(param[0] if shard == "w2" else param[0].chunk(2)[0], value)
            self.assertFalse(param.weight_loader(param, weight, name, shard, 0, True))
            self.assertTrue(param.weight_loader(param, weight, name, shard, row + n, True))
        b.initialize_storage(layer)
        manager = ExpertOffloadManager()
        manager.initialize(layer)
        self.assertFalse(b.adapter.raw_host)
        b.adapter.quant_scheme.process_weights_after_loading.assert_called_once_with(layer)
        for name, param in params.items():
            self.assertIs(getattr(layer, name), param)
            self.assertIs(param.weight_loader, loader)
        self.assertEqual(len(manager.full_pool.buffers), 1)
        self.assertEqual(layer.w2_weight_scale[:, 0, 0].tolist(), list(range(n)))
        return layer, b, manager

    def test_missing_and_incompatible_mapping(self):
        layer, b, _ = self.layer()
        with self.assertRaisesRegex(ValueError, "incomplete"):
            b.initialize_storage(layer)
        for mapping in ([-1, 0, -1, 1, -1, 2, -1, 3, -1, 4], [-1] * 5 + [0, 1, 2, 2, 4]):
            with self.subTest(mapping=mapping), self.assertRaisesRegex(ValueError, "AllGather"):
                self.layer(mapping=mapping)

    def test_host_loader_keeps_live_slots_and_rejects_duplicate_shards(self):
        layer, binding, _ = self.layer()
        param = layer.w2_weight
        original = param.data_ptr()
        weight = torch.full_like(param[0], 7)
        native_copy = torch.Tensor.copy_

        def check_destination(dst, src):
            self.assertEqual(param.data_ptr(), original)
            self.assertEqual(dst.data_ptr(), binding.adapter.raw_host["w2_weight"][0].data_ptr())
            return native_copy(dst, src)

        with patch.object(torch.Tensor, "copy_", check_destination):
            self.assertTrue(param.weight_loader(param, weight, "w2_weight", "w2", 7, True))
        with self.assertRaisesRegex(ValueError, "duplicate"):
            param.weight_loader(param, weight, "w2_weight", "w2", 7)
        with self.assertRaisesRegex(ValueError, "unexpected"):
            param.weight_loader(param, weight.unsqueeze(0), "w2_weight", "w2", 8)
        with self.assertRaises(RuntimeError):
            param.weight_loader(param, weight[:, :2], "w2_weight", "w2", 8)
        self.assertEqual(param.data_ptr(), original)
        self.assertIn(("w2_weight", 3, "w2"), binding.adapter.pending)

    def test_swap_and_overflow(self):
        for use_lrc, n, width, k in ((True, 5, 4, 2), (False, 7, 8, 3)):
            with self.subTest(use_lrc=use_lrc):
                layer, b, manager = self.load(n=n, width=width, k=k, slots=k)
                manager.has_prefill = False
                b.use_lrc = use_lrc
                manager.prepare_decode_rows(
                    SimpleNamespace(num_scheduled_tokens=[2, 1, 1], is_prefilling_np=[True, False, False]), False
                )
                self.assertEqual(manager.decode_rows, (2, 3))
                for active in ({0, 1}, {0, n - 1}, {0, n - 1}, set(), set(range(n)), set(range(k))):
                    before = b.slot_to_expert
                    b.counts_cpu.copy_(torch.tensor([int(i in active) for i in range(n)]).cumsum(0))
                    b._decode(0, [[e + n for e in sorted(active)]], None, full=False)
                    self.assertFalse(set(b.slot_to_expert) & b.host_rows.keys())
                    self.assertEqual(set(b.slot_to_expert) | b.host_rows.keys(), set(range(n)))
                    self.assertEqual(set(b.host_rows.values()), set(range(n - k)))
                    if len(active) > k or not active:
                        self.assertEqual(before, b.slot_to_expert)
                    else:
                        self.assertTrue(active.issubset(b.slot_to_expert))
                    for e in active:
                        self.assertTrue(torch.all(layer.w2_weight[e] == e))
                        self.assertTrue(torch.all(layer.w13_weight[e, width:] == e + 10))
                self.assertEqual(b.lrc.layer_step(0), 6)
                self.assertEqual(b.cache_fallbacks, 1)
                self.assertGreater(b.cache_d2h_bytes, 0)

    def test_failure_drains_without_publishing(self):
        _, b, _ = self.load()
        before = b.slot_to_expert, b.host_rows.copy()
        with (
            patch.object(sys.modules["acl"].rt, "memcpy_async", side_effect=[0, 0, 0, 7]),
            self.assertRaisesRegex(RuntimeError, "ACL error"),
        ):
            b._exchange({4}, full=False)
        self.assertEqual(before, (b.slot_to_expert, b.host_rows))
        self.assertEqual(self.rt.calls[-1], "sync")
        with self.assertRaisesRegex(RuntimeError, "reload"):
            b._exchange({0}, full=False)

    def test_completion_failure_does_not_publish_slots(self):
        _, binding, _ = self.load()
        before = binding.slot_to_expert, binding.host_rows.copy()
        with (
            patch.object(self.rt.stream, "synchronize", side_effect=RuntimeError("completion failed")),
            self.assertRaisesRegex(RuntimeError, "completion failed"),
        ):
            binding._exchange({4}, full=False)
        self.assertFalse(binding.valid)
        self.assertEqual((binding.slot_to_expert, binding.host_rows), before)

    def test_graph_reentry_and_warmup(self):
        layer, b, manager = self.load()
        self.rt.npu.is_current_stream_capturing = lambda: True
        manager.device = b.device
        manager.graph_load_stream = self.rt.stream
        desc = SimpleNamespace(num_tokens=1, uniform_token_count=1)
        self.assertTrue(manager._supports_graph_descriptor(desc))
        self.assertFalse(manager._supports_graph_descriptor(SimpleNamespace(num_tokens=2, uniform_token_count=1)))
        fused = SimpleNamespace(topk_ids=torch.tensor([[5, 9]]), topk_weights=torch.tensor([[0.2, 0.8]]))
        dispatch = SimpleNamespace(group_list=torch.tensor([1, 0, 0, 0, 1]), group_list_type=1)
        for dummy in (True, False):
            manager.prepare_cache_observation(int(not dummy), has_prefill=False)
            manager.run_fullgraph(b.prepare_dispatched, fused, dispatch)
            self.assertEqual(b.lrc.layer_step(0), int(not dummy))
        self.assertAlmostEqual(b.lrc.layer_states[0].router_score[4], 0.8)
        self.assertIn(4, b.slot_to_expert)
        self.assertTrue(torch.all(layer.w2_weight[4] == 4))
        manager.prepare_cache_observation(0, has_prefill=True)
        self.assertEqual(manager.dispatch_graph(None, 1, 1, 1, 0).cg_mode.name, "NONE")
        manager.prepare_cache_observation(1, has_prefill=False)
        self.assertIs(manager.dispatch_graph(lambda *a, **kw: desc, 1, 1, 1, 0), desc)
        manager.capture_stream(desc)
        manager.capture_stream(desc)
        manager.shutdown()
        self.rt.npu._unsubscribe_report.assert_called_once_with(self.rt.stream)

    def test_completion_follows_captured_nodes_across_graphs(self):
        first, a, manager = self.load()
        second, b, _ = self.load()
        with self.assertRaisesRegex(ValueError, "duplicate"):
            manager.initialize(torch.nn.ModuleList([first, second]))
        b.layer_name = "second"
        manager.initialize(torch.nn.ModuleList([first, second]))
        manager.device = a.device
        manager.graph_load_stream = self.rt.stream
        manager.prepare_cache_observation(1, has_prefill=False)
        self.rt.npu.is_current_stream_capturing = lambda: True
        fused = SimpleNamespace(topk_ids=torch.tensor([[5, 6]]), topk_weights=torch.ones(1, 2))
        dispatch = SimpleNamespace(group_list=torch.tensor([1, 1, 0, 0, 0]), group_list_type=1)
        graphs = []
        for order in ((b, a), (a, b, a)):
            manager.capture_stream(None)
            nodes: list[tuple[Callable[[int], None], int]] = []
            self.rt.npu._launch_host_func.side_effect = lambda stream, fn, arg, nodes=nodes: nodes.append((fn, arg))
            for binding in order:
                binding.prepare_dispatched(fused, dispatch)
            graphs.append(nodes)
        for graph in graphs:
            manager.graph_done.clear()
            for index, (callback, arg) in enumerate(graph):
                callback(arg)
                self.assertEqual(manager.graph_done.is_set(), index == len(graph) - 1)
        self.assertEqual((a.graph_calls, b.graph_calls), (3, 2))
        manager.shutdown()

    def test_callback_error_terminates_before_signalling_completion(self):
        _, binding, manager = self.load()
        manager.graph_load_stream = self.rt.stream
        manager.graph_done.clear()
        binding.observation_tokens_cpu.fill_(2)
        with (
            patch("vllm_ascend.distributed.expert_transfer.ep_offload.os._exit", side_effect=SystemExit(1)),
            self.assertRaises(SystemExit) as error,
        ):
            binding._update_ep_graph(1, 1, True)
        self.assertEqual(error.exception.code, 1)
        self.assertFalse(manager.graph_done.is_set())

    def test_replay_timeout_prevents_late_callback_reuse(self):
        _, binding, manager = self.load()
        with (
            patch.object(manager.graph_done, "wait", return_value=False),
            self.assertRaisesRegex(RuntimeError, "timed out"),
        ):
            manager.run_fullgraph(lambda: None)
        manager.graph_done.set()
        with self.assertRaisesRegex(RuntimeError, "reload"):
            manager.run_fullgraph(lambda: self.fail("replayed after timeout"))
        with self.assertRaisesRegex(RuntimeError, "reload"):
            binding.prepare_dispatched(None, None)

    def test_graph_capacity_across_layers_and_padded_dispatch(self):
        manager = ExpertOffloadManager()
        manager.ep = True
        manager.has_prefill = False
        for slots, top_k, limit in ((24, 6, 4), (36, 6, 6), (32, 8, 4), (64, 8, 8), (17, 6, 2)):
            with self.subTest(slots=slots, top_k=top_k):
                manager.bindings = {"first": SimpleNamespace(num_slots=slots, top_k=top_k)}
                for n in (1, limit, limit + 1):
                    desc = SimpleNamespace(num_tokens=n, uniform_token_count=1)
                    self.assertEqual(manager._supports_graph_descriptor(desc), n <= limit)
        manager.bindings = {
            "first": SimpleNamespace(num_slots=24, top_k=6),
            "second": SimpleNamespace(num_slots=7, top_k=2),
        }
        descs = {
            n: BatchExecutionDescriptor(cg_mode=CUDAGraphMode.FULL, num_reqs=n, num_tokens=n, uniform_token_count=1)
            for n in (1, 2, 4)
        }
        graph = object.__new__(CudaGraphManager)
        graph._capture_descs = {CUDAGraphMode.FULL: list(descs.values())}
        graph._candidates = {(3, 0): [descs[4]]}
        graph._decode_descs = {(1, 0, 1): [descs[n] for n in (1, 1, 2, 4, 4)]}
        graph._graphs_captured = True
        graph._lora_dispatch_map = {}
        manager.prepare_graph_capture(graph, lambda: False)
        self.assertEqual(graph._capture_descs[CUDAGraphMode.FULL], [descs[1], descs[2]])
        self.assertEqual(graph._candidates[(3, 0)], [])
        # Three real rows fit both layers. The only configured covering graph pads to four.
        for n in (1, 2, 3, 4, 1):
            actual = graph.dispatch(n, n, 1, 0)
            if n <= 2:
                self.assertEqual(actual, descs[n])
            else:
                self.assertEqual(actual.cg_mode, CUDAGraphMode.NONE)
                self.assertEqual(actual.num_tokens, n)
        manager.has_prefill = True
        self.assertEqual(graph.dispatch(2, 2, 1, 0).cg_mode, CUDAGraphMode.NONE)
        manager.has_prefill = False
        self.assertEqual(graph.dispatch(2, 2, 1, 0, num_ubatches=2).cg_mode, CUDAGraphMode.NONE)
        self.assertFalse(manager._supports_graph_descriptor(SimpleNamespace(num_tokens=2, uniform_token_count=2)))

    def test_graph_real_rows_exclude_padding_and_stale_tail(self):
        layer, b, manager = self.load(slots=4)
        self.rt.npu.is_current_stream_capturing = lambda: True
        manager.device = b.device
        manager.graph_load_stream = self.rt.stream
        fused = SimpleNamespace(
            topk_ids=torch.tensor([[5, 9], [7, 8]]), topk_weights=torch.tensor([[0.1, 0.9], [0.3, 0.7]])
        )
        counts = torch.tensor([1, 0, 1, 1, 1])
        dispatch = SimpleNamespace(group_list=counts.cumsum(0), group_list_type=0)
        for observed in (0, 1, 2):
            manager.prepare_cache_observation(observed, has_prefill=False)
            manager.run_fullgraph(b.prepare_dispatched, fused, dispatch)
            self.assertEqual(b.graph_calls, observed)
            for expert in (0, 2, 3, 4):
                self.assertTrue(torch.all(layer.w2_weight[expert] == expert))
        state = b.lrc.layer_states[0]
        self.assertEqual(state.step, 3)
        self.assertEqual(state.freq, [2, 0, 1, 1, 2])
        self.assertAlmostEqual(state.router_score[3], 0.7)
        fused.topk_ids = torch.tensor([[0, 1]])
        fused.topk_weights = torch.ones(1, 2)
        dispatch.group_list.zero_()
        manager.prepare_cache_observation(1, has_prefill=False)
        manager.run_fullgraph(b.prepare_dispatched, fused, dispatch)
        self.assertEqual(state.step, 4)
        self.assertEqual(state.freq, [2, 0, 1, 1, 2])
        fused.topk_ids = torch.zeros((3, 2), dtype=torch.long)
        with self.assertRaisesRegex(ValueError, "padded EP graph routes"):
            b.prepare_dispatched(fused, dispatch)

    def test_physical_padding_and_offset(self):
        padded = torch.empty((4, 4, 8), dtype=torch.int8)
        view = padded[:, :, :5]
        self.assertEqual(W8A8ExpertAdapter.row_bytes(view, 4), 32)
        with self.assertRaisesRegex(ValueError, "zero-offset"):
            W8A8ExpertAdapter.row_bytes(padded[:, :, 1:], 4)

    def test_eager_counts_and_mixed_history(self):
        _, b, manager = self.load()
        manager.prepare_decode_rows(
            SimpleNamespace(num_scheduled_tokens=[2, 1, 1], is_prefilling_np=[True, False, False]), False
        )
        fused = SimpleNamespace(
            topk_ids=torch.tensor([[5, 9], [6, 7], [1, 0], [2, 8]]),
            topk_weights=torch.tensor([[0.1, 0.9], [0.6, 0.4], [0.5, 0.5], [0.3, 0.7]]),
        )
        dispatch = SimpleNamespace(group_list=torch.ones(5, dtype=torch.long), group_list_type=1)
        b.prepare_dispatched(fused, dispatch)
        self.assertEqual(b.lrc.layer_step(0), 2)
        self.assertEqual(b.lrc.layer_states[0].freq, [0, 0, 0, 1, 0])
        self.assertAlmostEqual(b.lrc.layer_states[0].router_score[3], 0.7)
        self.assertEqual(b.slot_to_expert, (0, 1))
        dispatch.group_list_type = 0
        dispatch.group_list = torch.tensor([1, 2, 0, 0, 0])
        with self.assertRaisesRegex(ValueError, "counts"):
            b.prepare_dispatched(fused, dispatch)
