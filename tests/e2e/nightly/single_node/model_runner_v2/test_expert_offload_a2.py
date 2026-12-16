# SPDX-License-Identifier: Apache-2.0
"""Manual four-card A2 checkpoint regression. PR four_card runners use A3."""

import gc
import json
import math
from pathlib import Path

import pytest
import torch
from safetensors.torch import save_file
from transformers import Qwen3MoeConfig
from vllm import LLM, SamplingParams

import vllm_ascend
from vllm_ascend.distributed.expert_transfer.expert_offload_utils import get_manager


def _checkpoint(root):
    """Use three prompt endings with distinct, repeatable routes on the same rank."""
    width, experts, vocab = 256, 32, 256
    Qwen3MoeConfig(
        vocab_size=vocab,
        hidden_size=width,
        intermediate_size=512,
        moe_intermediate_size=width,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=4,
        head_dim=64,
        num_experts=experts,
        num_experts_per_tok=2,
        norm_topk_prob=True,
        max_position_embeddings=256,
        tie_word_embeddings=False,
        bos_token_id=0,
        eos_token_id=1,
        architectures=["Qwen3MoeForCausalLM"],
        quantization_config={"quant_method": "ascend", "model_quant_type": "W8A8_DYNAMIC"},
    ).save_pretrained(root)
    rng = torch.Generator().manual_seed(17)
    weights = {}
    description = {"model_quant_type": "W8A8_DYNAMIC", "group_size": 0}

    def floating(name, shape, norm=False):
        weights[name] = (torch.ones(shape) if norm else torch.randn(shape, generator=rng) * 0.005).bfloat16()
        description[name] = "FLOAT"
        return weights[name]

    embeddings = floating("model.embed_tokens.weight", (vocab, width))
    head = floating("lm_head.weight", (vocab, width))
    for i in range(3):
        embeddings[41 + i, i] = 1
        head[41 + i, i] = 0.25
    floating("model.norm.weight", (width,), True)
    for i in range(2):
        prefix = f"model.layers.{i}"
        for norm in ("input_layernorm", "post_attention_layernorm"):
            floating(f"{prefix}.{norm}.weight", (width,), True)
        for proj in ("q", "k", "v", "o"):
            floating(f"{prefix}.self_attn.{proj}_proj.weight", (width, width))
        for norm in ("q_norm", "k_norm"):
            floating(f"{prefix}.self_attn.{norm}.weight", (64,), True)
        gate = floating(f"{prefix}.mlp.gate.weight", (experts, width))
        # B2 fills four slots. B3 needs six experts on one rank while
        # other ranks still participate with empty groups.
        for column, pair in enumerate(((4, 5), (0, 1), (2, 3))):
            gate[[8 * i + e for e in pair], column] = 1
        for e in range(experts):
            for proj in ("gate_proj", "up_proj", "down_proj"):
                key = f"{prefix}.mlp.experts.{e}.{proj}"
                weights[key + ".weight"] = torch.randint(-8, 8, (width, width), generator=rng, dtype=torch.int8)
                weights[key + ".weight_scale"] = torch.full((width, 1), 0.001 * (e + 1) / experts, dtype=torch.bfloat16)
                weights[key + ".weight_offset"] = torch.zeros((width, 1), dtype=torch.bfloat16)
                description[key + ".weight"] = "W8A8_DYNAMIC"
    # Split gate and up projections across files to exercise out-of-order loads.
    for index, up in enumerate((True, False)):
        shard = {k: v for k, v in weights.items() if (".up_proj." in k) == up}
        save_file(shard, root / f"model-{index}.safetensors", metadata={"format": "pt"})
    (root / "quant_model_description.json").write_text(json.dumps(description), encoding="utf-8")


class ExpertOffloadAuditWorker:
    def expert_offload_a2_audit(self, close=False):
        return _audit(self, close)


def _audit(worker, close=False):
    runner = worker.model_runner
    manager = get_manager(runner.model)
    report = {"source": str(Path(vllm_ascend.__file__).resolve()), "layers": []}
    if manager is not None:
        assert len(manager.full_pool.buffers) == 1
        report["captured"] = runner.cudagraph_manager.captured_token_counts() if runner.cudagraph_manager else []
        for b in manager.bindings.values():
            assert b.valid and not b.adapter.pending
            assert not set(b.slot_to_expert).intersection(b.host_rows)
            assert set(b.slot_to_expert).union(b.host_rows) == set(range(b.num_experts))
            report["layers"].append(
                {
                    "owned": [e for e, row in enumerate(b.adapter.mapping) if row >= 0],
                    "steps": b.lrc.layer_step(0),
                    "calls": b.cache_calls,
                    "replays": b.graph_calls,
                    "fallback": b.cache_fallbacks,
                    "writeback": b.cache_d2h_bytes,
                    "reads": b.cache_h2d_bytes,
                }
            )
    if close:
        runner.shutdown()
        assert get_manager(getattr(runner, "model", None)) is None
        assert manager is None or not manager.graph_streams
    return report


def _generate_batch(llm, batch):
    # Admit a complete batch so a staggered B1 tail cannot masquerade as B2.
    client = llm.llm_engine.engine_core
    client.call_utility("pause_scheduler", "keep", False)
    try:
        llm.enqueue(
            [{"prompt_token_ids": tokens} for tokens in batch],
            SamplingParams(temperature=0, ignore_eos=True, max_tokens=8, logprobs=3),
            use_tqdm=False,
        )
    finally:
        client.call_utility("resume_scheduler")
    return llm.wait_for_completion(use_tqdm=False)


def _run(model, enabled, graph, asynchronous):
    prompts = [list(range(i + 2, i + 42)) for i in range(3)]
    batches = [[prompts[0]], prompts[:2], prompts, [prompts[1]]]
    options = (
        {"compilation_config": {"mode": 0, "cudagraph_mode": "FULL_DECODE_ONLY", "cudagraph_capture_sizes": [1, 2, 4]}}
        if graph
        else {}
    )
    llm = LLM(
        model=str(model),
        worker_extension_cls=f"{__name__}.ExpertOffloadAuditWorker",
        skip_tokenizer_init=True,
        tensor_parallel_size=4,
        enable_expert_parallel=True,
        dtype="bfloat16",
        quantization="ascend",
        max_model_len=128,
        max_num_batched_tokens=128,
        max_num_seqs=4,
        enable_prefix_caching=False,
        kv_cache_memory_bytes=64 * 1024 * 1024,
        seed=17,
        async_scheduling=asynchronous,
        enforce_eager=not graph,
        additional_config={"expert_offload_config": {"enabled": True, "num_device_experts": 4}} if enabled else {},
        **options,
    )
    results = []
    try:
        cfg = llm.llm_engine.vllm_config
        assert cfg.scheduler_config.async_scheduling == asynchronous
        source = str(Path(vllm_ascend.__file__).resolve())
        start = llm.collective_rpc("expert_offload_a2_audit")
        assert len(start) == 4 and all(r["source"] == source for r in start)
        print("Main and worker sources", source, [r["source"] for r in start])
        if enabled:
            assert all(r["captured"] == ([1, 2] if graph else []) for r in start)
            for i in range(2):
                assert sorted(e for r in start for e in r["layers"][i]["owned"]) == list(range(32))
            assert all(layer["steps"] == 0 for r in start for layer in r["layers"])
        else:
            assert all(not r["layers"] for r in start)
        for batch in batches:
            outputs = _generate_batch(llm, batch)
            for request, tokens in zip(outputs, batch, strict=True):
                assert list(request.prompt_token_ids) == tokens
                output = request.outputs[0]
                assert len(output.token_ids) == len(output.logprobs) == 8
                for token, row in zip(output.token_ids, output.logprobs):
                    assert math.isfinite(row[token].logprob)
                    results.append((token, row[token].logprob, sorted((k, v.logprob) for k, v in row.items())))
            end = llm.collective_rpc("expert_offload_a2_audit")
            if enabled:
                expected = 7 if graph and len(batch) <= 2 else 0
                for before, after in zip(start, end, strict=True):
                    for left, right in zip(before["layers"], after["layers"], strict=True):
                        assert right["calls"] - left["calls"] == 8
                        assert right["steps"] - left["steps"] == 7 * len(batch)
                        assert right["replays"] - left["replays"] == expected
                if len(batch) == 3:
                    assert any(layer["fallback"] > 0 for r in end for layer in r["layers"])
                print("Batch size, verified graph replays per layer and rank", len(batch), expected)
            start = end
        if enabled:
            assert any(layer["writeback"] > 0 for r in end for layer in r["layers"])
            assert all(layer["steps"] == 49 for r in end for layer in r["layers"])
        assert len(llm.collective_rpc("expert_offload_a2_audit", args=(True,))) == 4
    finally:
        llm.llm_engine.engine_core.shutdown(timeout=45)
        del llm
        gc.collect()
    return results


def test_ep_offload_mrv2(tmp_path):
    _checkpoint(tmp_path)
    reference = _run(tmp_path, False, False, False)
    assert len(reference) == 56
    for graph in (False, True):
        for asynchronous in (False, True):
            actual = _run(tmp_path, True, graph, asynchronous)
            assert len(actual) == len(reference)
            for expected, observed in zip(reference, actual):
                assert expected[0] == observed[0]
                assert observed[1] == pytest.approx(expected[1], abs=1e-3, rel=1e-3)
            print(
                "Graph, async, matching top-3 steps",
                graph,
                asynchronous,
                sum(a[2] == b[2] for a, b in zip(reference, actual)),
            )
