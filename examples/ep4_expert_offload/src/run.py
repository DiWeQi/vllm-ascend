"""Offline four-card greedy generation. P4_LAYERS < 43 is a wiring test only."""

import json
import os
import time
from pathlib import Path


def run():
    from vllm import LLM, SamplingParams

    # isort: split
    import vllm_ascend

    root = Path(os.environ["P4_RUN"])
    count = int(os.getenv("P4_LAYERS", "43"))
    graph = os.environ.get("P4_GRAPH") == "1"
    if graph and os.getenv("P4_CHECK") == "1":
        raise ValueError("The extra resident reference is eager-only. Use P4_AUDIT=1 for graph replay.")
    graph_options = {}
    if graph:
        graph_options["compilation_config"] = {
            "cudagraph_mode": "FULL_DECODE_ONLY",
            "cudagraph_capture_sizes": [1],
        }
    print("P4 plugin", vllm_ascend.__file__, flush=True)
    assert Path(vllm_ascend.__file__).resolve().is_relative_to(Path("overlay").resolve())
    (root / "mode").write_text("pool")
    start = time.monotonic()
    llm = LLM(
        model=os.environ["P4_MODEL"],
        tensor_parallel_size=4,
        enable_expert_parallel=True,
        max_model_len=int(os.getenv("P4_CONTEXT", "4096")),
        max_num_batched_tokens=512,
        max_num_seqs=1,
        block_size=128,
        dtype="bfloat16",
        tokenizer_mode="deepseek_v4",
        quantization="ascend",
        attention_config={"indexer_kv_dtype": "int8"},
        enable_prefix_caching=False,
        enforce_eager=not graph,
        **graph_options,
        async_scheduling=False,
        gpu_memory_utilization=float(os.getenv("P4_UTIL", "0.88")),
        hf_overrides={"num_hidden_layers": count} if count < 43 else {},
        seed=13,
        disable_log_stats=False,
    )
    print(f"P4 engine ready {time.monotonic() - start:.1f}s", flush=True)
    prompt = os.getenv("P4_PROMPT", "The capital of France is")
    history = None
    for item in os.getenv("P4_CASES", "pool:4,swap:4,heat:12").split(","):
        mode, length = item.split(":")
        (root / "mode").write_text(mode)
        t0 = time.monotonic()
        params = SamplingParams(temperature=0, max_tokens=int(length), ignore_eos=True, logprobs=3)
        r = llm.generate([prompt], params, use_tqdm=False)[0]
        elapsed = time.monotonic() - t0
        out = r.outputs[0]
        ids = list(out.token_ids)
        scores = [{str(k): entry.logprob for k, entry in d.items()} for d in out.logprobs]
        n = min(len(ids), len(history[0])) if history else 0
        report = dict(
            requested_graph=graph,
            layers=count,
            mode=mode,
            prompt_tokens=len(r.prompt_token_ids),
            text=out.text,
            ids=ids,
            seconds=elapsed,
            output_tps=len(ids) / elapsed,
            compared=n,
            id_match=history is None or ids[:n] == history[0][:n],
            logprob_match=history is None or scores[:n] == history[1][:n],
        )
        if r.metrics is not None and len(ids) > 1:
            elapsed_gen = r.metrics.last_token_ts - r.metrics.first_token_ts
            if elapsed_gen > 0:
                report.update(
                    ttft_s=r.metrics.first_token_latency,
                    tpot_ms=elapsed_gen * 1000 / (len(ids) - 1),
                    decode_tps=(len(ids) - 1) / elapsed_gen,
                )
        print("P4 RESULT", json.dumps(report, ensure_ascii=False), flush=True)
        with (root / "results.jsonl").open("a") as f:
            f.write(json.dumps(dict(report, scores=scores)) + "\n")
        if history is None:
            history = ids, scores


if __name__ == "__main__":
    run()
