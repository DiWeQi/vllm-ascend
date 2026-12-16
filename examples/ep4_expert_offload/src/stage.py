"""Create a process-local vLLM-Ascend overlay. Never edit the installed package."""

import os
import shutil
from pathlib import Path

root = Path(__file__).resolve().parents[1]
base = Path(os.environ.get("P4_ASCEND", "/vllm-workspace/vllm-ascend/vllm_ascend")).resolve()
out = root / "overlay/vllm_ascend"
if not out.exists():
    shutil.copytree(base, out, ignore=shutil.ignore_patterns("__pycache__"))
if out.resolve() == base:
    raise ValueError("Use an isolated overlay")


def patch(file, changes):
    source = (base / file).read_text()
    for old, new in changes:
        if source.count(old) != 1:
            raise RuntimeError(f"Unexpected vLLM-Ascend source for {file}: {old!r}")
        source = source.replace(old, new)
    (out / file).write_text(source)


patch(
    "quantization/methods/w8a8/w8a8_dynamic.py",
    [
        (
            '        param_dict["w13_weight"] = torch.empty(',
            """        import p4runtime
        p4runtime.validate_dimensions(num_experts, hidden_sizes, intermediate_size_per_partition)
        num_experts = 1  # bounded placeholder, never used for inference
        param_dict["w13_weight"] = torch.empty(""",
        ),
        (
            "        layer.w13_weight.data = layer.w13_weight.data.transpose(1, 2).contiguous()",
            """        import p4runtime
        if hasattr(layer, "p4_cache"):
            return
        p4runtime.load_native(layer)
        layer.w13_weight.data = layer.w13_weight.data.transpose(1, 2).contiguous()""",
        ),
        (
            "    def _get_mlp_weights(self, layer: torch.nn.Module) -> tuple:",
            """        p4runtime.publish(layer)

    def _get_mlp_weights(self, layer: torch.nn.Module) -> tuple:""",
        ),
    ],
)
patch(
    "models/deepseek_v4/model.py",
    [
        (
            "        for name, loaded_weight in weights:",
            """        import p4runtime
        for name, loaded_weight in weights:
            if p4runtime.deferred(name):
                continue""",
        ),
        (
            "        return loaded_params",
            """        p4runtime.finish_load(self, loaded_params)
        return loaded_params""",
        ),
    ],
)
patch(
    "ops/fused_moe/moe_comm_method.py",
    [
        (
            "        mlp_compute_input = build_mlp_compute_input(",
            """        import p4runtime
        p4runtime.before_mlp(fused_experts_input, token_dispatch_output)
        mlp_compute_input = build_mlp_compute_input(""",
        ),
        (
            "            mlp_output, before_gmm2_evt = apply_moe_mlp(mlp_compute_input, quant_method)",
            """            snapshot = p4runtime.snapshot_for_comparison(mlp_compute_input)
            mlp_output, before_gmm2_evt = apply_moe_mlp(mlp_compute_input, quant_method)
            if snapshot is not None:
                p4runtime.compare_native(snapshot, mlp_output, quant_method, apply_moe_mlp)""",
        ),
    ],
)
patch(
    "worker/v2/aclgraph_utils.py",
    [
        (
            "        expert_offload.prepare_graph_capture(self, super().needs_capture)",
            """        expert_offload.prepare_graph_capture(self, super().needs_capture)
        import p4runtime
        p4runtime.configure_graph(self)""",
        ),
    ],
)
patch(
    "worker/v2/model_runner.py",
    [
        (
            "        expert_offload.shutdown(self)",
            """        import p4runtime
        p4runtime.shutdown_graph()
        expert_offload.shutdown(self)""",
        )
    ],
)
print(f"Prepared {out} from {base}")
