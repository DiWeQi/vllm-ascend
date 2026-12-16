"""Run without a device using Python's unittest discover."""

import importlib.util
import random
import sys
import unittest
from dataclasses import dataclass
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, patch


def runtime():
    spec = importlib.util.spec_from_file_location("pilot", Path(__file__).resolve().parents[1] / "src/p4runtime.py")
    mod = importlib.util.module_from_spec(spec)
    libs = {key: MagicMock() for key in ("acl", "torch", "torch_npu", "safetensors")}
    with patch.dict(sys.modules, libs), patch.dict("os.environ", P4_MODEL=".", P4_RUN=".", P4_SLOTS="24"):
        spec.loader.exec_module(mod)
    return mod


class Swaps(unittest.TestCase):
    def setUp(self):
        rt = self.rt = runtime()
        self.c = c = rt.Cache.__new__(rt.Cache)
        c.slot = {e: e for e in range(24)}
        c.backing = {e: e - 24 for e in range(24, 64)}
        c.hot, c.valid = [0.0] * 64, True
        c.g, c.h, c.pool = list(range(24)), list(range(24, 64)), [None] * 64

        def transfer(dst, di, src, si, kind, st):
            dst[di] = src[si]

        rt.transfer = transfer

    def test_reference_survives_fused_op_disposal(self):
        class Data(list):
            def clone(self):
                return Data(self)

        @dataclass(frozen=True)
        class Inputs:
            layer: object
            hidden_states: Data
            group_list: Data
            dynamic_scale: Data
            topk_scales: Data | None

        rt = self.rt
        rt.CHECK = True
        rt.TRACE.append([0, "swap", 1])
        layer = SimpleNamespace(p4_cache=SimpleNamespace(reference=object()))
        tensors = Inputs(layer, Data([7, 9]), Data([1]), Data([0.25]), None)
        snapshot = rt.snapshot_for_comparison(tensors)
        tensors.hidden_states.clear()
        tensors.group_list.clear()
        tensors.dynamic_scale.clear()
        self.assertEqual(snapshot.hidden_states, [7, 9])
        self.assertEqual(snapshot.group_list, [1])
        self.assertEqual(snapshot.dynamic_scale, [0.25])
        self.assertIsNone(snapshot.topk_scales)
        self.assertIs(snapshot.layer, layer)

    def test_only_routed_weights_are_deferred_in_target_layers(self):
        self.rt.COUNT = 43
        self.assertTrue(self.rt.deferred("layers.42.ffn.experts.255.w3.weight_scale"))
        self.assertTrue(self.rt.deferred("layers.0.ffn.experts.0.w2.weight"))
        self.assertFalse(self.rt.deferred("layers.0.ffn.shared_experts.w1.weight"))
        self.assertFalse(self.rt.deferred("layers.0.ffn.gate.weight"))

    def test_count_and_cumulative_dispatch(self):
        a = [2, 0, 1] + [0] * 61
        self.assertEqual(self.rt.decode_counts(a, 1), a)
        self.assertEqual(self.rt.decode_counts([2, 2] + [3] * 62, 0), a)
        with self.assertRaisesRegex(ValueError, "Invalid EP counts"):
            self.rt.decode_counts([1] + [0] * 63, 0)

    def test_random(self):
        rng = random.Random(17)
        c = self.c
        for _ in range(500):
            ids = sorted(rng.sample(range(64), rng.choice([0, 1, 2, 3, 6, 24, 25, 64])))
            c.pool[:] = [None] * 64
            prev = c.slot.copy()
            mode = rng.choice(("static", "pool", "heat", "swap"))
            h, m, w, full = c.materialize(ids, mode)
            what = list(range(64)) if full else ids
            self.assertEqual([c.pool[e] for e in what], what)
            self.assertEqual(h + m, len(what))
            self.assertEqual(sorted(c.g + c.h), list(range(64)))
            self.assertEqual(c.slot, {e: s for s, e in enumerate(c.g)})
            self.assertEqual(c.backing, {e: s for s, e in enumerate(c.h)})
            for e in set(ids) & prev.keys():
                self.assertEqual(c.slot[e], prev[e])
            if full or mode == "static":
                self.assertEqual(c.slot, prev)
            else:
                self.assertTrue(set(ids) <= c.slot.keys())
                self.assertEqual(w, m)

    def test_fail_closed(self):
        self.rt.transfer = MagicMock(side_effect=[None, RuntimeError("copy")])
        with self.assertRaisesRegex(RuntimeError, "copy"):
            self.c.materialize([25], "swap")
        with self.assertRaisesRegex(RuntimeError, "Invalid residency"):
            self.c.materialize([0], "static")


if __name__ == "__main__":
    unittest.main()
