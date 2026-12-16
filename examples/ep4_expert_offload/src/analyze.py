"""Postprocess completed B1, single-chunk runs. Reject missing/extra steps."""

import argparse
import csv
import json
from pathlib import Path
from statistics import mean, median


def rows(p):
    return [json.loads(line) for line in p.read_text(encoding="utf8").splitlines()]


def dma(root):
    data = [json.loads((root / f"dma_{i}.json").read_text(encoding="utf8")) for i in range(4)]
    assert all(d["roundtrip"] and d["format"] == 29 for d in data)
    result = {}
    for k in data[0]["bench"]:
        samples = [d["bench"][k]["ms"] for d in data]
        slowest = [max(per_rank) for per_rank in zip(*samples, strict=True)]
        result[k] = dict(
            rank_p50=[round(median(s), 4) for s in samples],
            max_rank_p50=round(median(slowest), 4),
            max_rank_p95=round(sorted(slowest)[int(0.95 * len(slowest))], 4),
        )
    return result


def summarize(root):
    results = rows(root / "results.jsonl")
    if not results:
        raise ValueError("No completed generation")
    traces = [rows(root / f"trace{i}.jsonl") for i in range(4)]
    assert len({len(t) for t in traces}) == 1
    steps = list(zip(*traces, strict=True))
    extra = len(steps) - sum(len(r["ids"]) for r in results)
    assert extra >= 0 and all(r["prompt_tokens"] <= 512 for r in results)
    pos = extra
    summary = {"engine_profile_steps": extra, "cases": []}
    first_by_mode = {}
    for case in results:
        n = len(case["ids"])
        req = steps[pos : pos + n]
        pos += n
        assert len(req) == n
        slow_ms, hit, loaded, evicted, active, full = [], [], [], [], [], []
        bad_prefill = bad_decode = audited = rank_drift = mapping_errors = 0
        graph_steps = 0
        for j, step in enumerate(req):
            assert all(len(rank) == case["layers"] for rank in step)
            if "requested_graph" in case:
                paths = {r[-1] for rank in step for r in rank}
                if len(paths) != 1 or not paths <= {"graph", "eager"}:
                    raise ValueError(f"Inconsistent execution paths at step {j}: {paths}")
                if not j and "graph" in paths and case["prompt_tokens"] > 1:
                    raise ValueError("Multi-token prefill entered a B1 decode graph")
                if j and "graph" in paths:
                    graph_steps += 1
            layers = list(zip(*step, strict=True))
            for i, four in enumerate(layers):
                assert all(r[0] == i for r in four)
                if j > 0:
                    assert all(r[1] == case["mode"] for r in four), (i, j, four)
                targets = 6 * (case["prompt_tokens"] if not j else 1)
                if sum(r[2] for r in four) != targets:
                    bad_prefill += int(not j)
                    bad_decode += int(j != 0)
                if all(len(row) >= 12 for row in four):
                    audited += 1
                    reference = four[0][10]
                    rank_drift += int(any(r[10] != reference for r in four[1:]))
                    invalid = len(reference) != targets
                    for rank, row in enumerate(four):
                        assigned = [v % 64 for v in reference if v // 64 == rank]
                        invalid |= sorted(set(assigned)) != row[11] or len(assigned) != row[2]
                    mapping_errors += int(invalid)
            if not j:
                continue
            records = [r for rank in step for r in rank]
            active.append(sum(r[3] for r in records))
            hit.append(sum(r[4] for r in records))
            loaded.append(sum(r[5] for r in records))
            evicted.append(sum(r[6] for r in records))
            full.append(sum(int(r[7]) for r in records))
            slow_ms.append(sum(max(r[9] for r in four) for four in layers))
        entry = {
            k: case[k]
            for k in (
                "mode",
                "layers",
                "seconds",
                "prompt_tokens",
                "output_tps",
                "decode_tps",
                "ttft_s",
                "tpot_ms",
                "id_match",
                "logprob_match",
                "compared",
            )
            if k in case
        }
        entry.update(
            out=n,
            prefill_route_errors=bad_prefill,
            decode_route_errors=bad_decode,
            id_audit_layers=audited,
            rank_topk_drift=rank_drift,
            dispatch_mismatches=mapping_errors,
            mean_h2d_gib=mean(loaded) * 24 / 1024,
            mean_d2h_gib=mean(evicted) * 24 / 1024,
            pool_calls=sum(full),
            mean_step_slowest_copy_ms=mean(slow_ms),
            mean_active=mean(active),
            hit_rate=None if sum(full) else sum(hit) / sum(active),
        )
        first_by_mode.setdefault(case["mode"], case)
        if "static" in first_by_mode:
            ref = first_by_mode["static"]
            common_n = min(len(ref["ids"]), n)
            entry["compared_to_static"] = common_n
            entry["static_ids_equal"] = ref["ids"][:common_n] == case["ids"][:common_n]
            entry["static_logprobs_equal"] = ref["scores"][:common_n] == case["scores"][:common_n]
        if "requested_graph" in case:
            entry.update(
                requested_graph=case["requested_graph"],
                graph_decode_steps=graph_steps,
                eager_decode_steps=n - 1 - graph_steps,
                execution_matches_request=graph_steps == (n - 1 if case["requested_graph"] else 0),
            )
        if case["compared"]:
            ref = results[0]
            common = list(zip(case["ids"], ref["ids"]))
            entry["first_mismatch"] = next((i for i, (a, b) in enumerate(common) if a != b), None)
            gaps = [abs(x[str(t)] - y[str(t)]) for (t, k), x, y in zip(common, case["scores"], ref["scores"]) if t == k]
            entry["max_common_token_logprob_delta"] = max(gaps, default=None)
        summary["cases"].append(entry)
    for rank in range(4):
        path = root / f"check{rank}.jsonl"
        if not path.exists():
            continue
        checks = rows(path)
        assert all(r["match"] for r in checks)
        summary.setdefault("native_mlp_comparisons", []).append(
            dict(rank=rank, calls=len(checks), rows=sum(r["rows"] for r in checks))
        )
    if (root / "monitor.csv").exists():
        with (root / "monitor.csv").open() as f:
            series = list(csv.DictReader(f))
        summary["sampled_max"] = {k: max(float(row[k]) for row in series if row[k]) for k in series[0] if k != "unix"}
    summary["route_checks_passed"] = all(
        not (c["prefill_route_errors"] or c["decode_route_errors"] or c["rank_topk_drift"] or c["dispatch_mismatches"])
        for c in summary["cases"]
    )
    return summary


if __name__ == "__main__":
    args = argparse.ArgumentParser()
    args.add_argument("directory", type=Path)
    args.add_argument("--dma", action="store_true")
    opt = args.parse_args()
    summary = dma(opt.directory) if opt.dma else summarize(opt.directory)
    print(json.dumps(summary, indent=2))
    if summary.get("route_checks_passed") is False:
        raise SystemExit("Route mismatch. This run is diagnostic only.")
    if any(not c.get("execution_matches_request", True) for c in summary.get("cases", [])):
        raise SystemExit("Requested execution path differs from the measured path.")
