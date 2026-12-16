"""Check paired cold B1 runs, including actual replay and per-step expert activity."""

import argparse
import json
from pathlib import Path

if __package__:
    from .analyze import rows, summarize
else:
    from analyze import rows, summarize


def compare(eager, graph):
    base, candidate = [summarize(path) for path in (eager, graph)]
    (r,), (g,) = [rows(path / "results.jsonl") for path in (eager, graph)]
    a, b = base["cases"][0], candidate["cases"][0]
    n = b["out"]
    if not all(a[k] == b[k] for k in ("layers", "mode", "out", "prompt_tokens")):
        raise ValueError("Mismatched benchmark sizes or cache policy")
    if not all(x["route_checks_passed"] for x in (base, candidate)):
        raise ValueError("Invalid local or global routes")
    if not all(c["id_audit_layers"] == n * c["layers"] for c in (a, b)):
        raise ValueError("Incomplete audit. Use P4_AUDIT=1 and a prompt of at most 128 tokens")
    if a.get("requested_graph") or not b.get("requested_graph") or not b["execution_matches_request"]:
        raise ValueError("Pair needs an eager reference and complete graph decode")
    route_diffs = copy_diffs = callbacks = 0
    for rank in range(4):
        ref, target = [rows(path / f"trace{rank}.jsonl")[-n:] for path in (eager, graph)]
        for j, (x, y) in enumerate(zip(ref, target, strict=True)):
            for left, right in zip(x, y, strict=True):
                route_diffs += int(left[10:12] != right[10:12])
                copy_diffs += int(left[:8] != right[:8])
                if j and right[-1] == "graph":
                    callbacks += 1

    def first(a, b):
        return next((i for i, (x, y) in enumerate(zip(a, b, strict=True)) if x != y), None)

    scores_equal = sum(s == t for s, t in zip(r["scores"], g["scores"], strict=True))
    ids_equal = sum(s == t for s, t in zip(r["ids"], g["ids"], strict=True))
    return dict(
        steps=n - 1,
        actual_replay_steps=b["graph_decode_steps"],
        callback_count=callbacks,
        expected_callbacks=(n - 1) * 4 * b["layers"],
        prompt_tokens=a["prompt_tokens"],
        output_tokens=n,
        equal_tokens=ids_equal,
        first_id_diff=first(r["ids"], g["ids"]),
        equal_top3_scores=scores_equal,
        first_score_diff=first(r["scores"], g["scores"]),
        unequal_rank_layer_routes=route_diffs,
        unequal_rank_layer_load_counts=copy_diffs,
        changes_percent={
            key: 100 * (b[key] / a[key] - 1)
            for key in ["ttft_s", "tpot_ms", "output_tps", "decode_tps", "mean_step_slowest_copy_ms"]
        },
        eager=a,
        graph=b,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("eager", type=Path)
    parser.add_argument("graph", type=Path)
    args = parser.parse_args()
    print(json.dumps(compare(args.eager, args.graph), indent=2))
