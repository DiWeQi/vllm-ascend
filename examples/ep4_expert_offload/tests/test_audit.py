"""Ensure loss or duplication of expert routes is visible in telemetry."""

import json
import tempfile
import unittest
from pathlib import Path

from src.analyze import summarize


class RouteAudit(unittest.TestCase):
    def case(self, wrong_rank=False, wrong_ids=False, wrong_count=False, replay=None):
        with tempfile.TemporaryDirectory() as t:
            root = Path(t)
            req = {
                "prompt_tokens": 1,
                "mode": "static",
                "ids": [1, 2],
                "scores": [{}, {}],
                "layers": 1,
                "compared": 0,
            }
            if replay is not None:
                req["requested_graph"] = True
            (root / "results.jsonl").write_text(json.dumps(req) + "\n", encoding="utf8")
            global_ids = [0, 2, 67, 68, 72, 192]
            for r in range(4):
                local = [v % 64 for v in global_ids if v // 64 == r]
                n = len(local)
                row = [0, "static", n, n, n, 0, 0, False, 0.1, 0.2, global_ids[:], local]
                prefill = json.dumps([row + (["eager"] if replay is not None else [])])
                if replay is not None:
                    row.append(replay[r])
                if r == 1 and wrong_rank:
                    row[10][1] = 8
                if r == 0 and wrong_ids:
                    row[11][0] = 1
                if r == 3 and wrong_count:
                    row[2] = 0
                (root / f"trace{r}.jsonl").write_text(prefill + "\n" + json.dumps([row]) + "\n", encoding="utf8")
            return summarize(root)

    def test_all_routes_valid_with_empty_rank(self):
        self.assertTrue(self.case()["route_checks_passed"])

    def test_all_ranks_replayed(self):
        x = self.case(replay=["graph"] * 4)["cases"][0]
        self.assertTrue(x["execution_matches_request"])
        self.assertEqual(x["graph_decode_steps"], 1)

    def test_unexpected_fallback(self):
        x = self.case(replay=["eager"] * 4)["cases"][0]
        self.assertFalse(x["execution_matches_request"])
        self.assertEqual(x["eager_decode_steps"], 1)

    def test_mixed_paths(self):
        with self.assertRaisesRegex(ValueError, "Inconsistent"):
            self.case(replay=["graph"] * 3 + ["eager"])

    def test_rank_drift(self):
        x = self.case(wrong_rank=True)
        self.assertEqual(x["cases"][0]["rank_topk_drift"], 1)
        self.assertFalse(x["route_checks_passed"])

    def test_wrong_mapping_with_correct_total(self):
        x = self.case(wrong_ids=True)
        self.assertEqual(x["cases"][0]["dispatch_mismatches"], 1)
        self.assertFalse(x["route_checks_passed"])

    def test_missing_expert(self):
        x = self.case(wrong_count=True)
        self.assertEqual(x["cases"][0]["decode_route_errors"], 1)
        self.assertFalse(x["route_checks_passed"])
