# SPDX-License-Identifier: Apache-2.0
"""MoE quantization extension owned entirely by expert offload."""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch

from vllm_ascend.ascend_forward_context import _EXTRA_CTX
from vllm_ascend.quantization.method_adapters import AscendFusedMoEMethod
from vllm_ascend.quantization.quant_type import QuantType

if TYPE_CHECKING:
    from vllm_ascend.ascend_config import ExpertOffloadConfig


class ExpertOffloadMoEMethod(AscendFusedMoEMethod):
    """Reuse native weight creation and execution with bounded expert storage."""

    # Prevent the loader from moving the complete CPU layer to the NPU.
    requires_device_loading: bool = False

    def __init__(self, native_method, moe_config, expert_offload_config: ExpertOffloadConfig) -> None:
        if not isinstance(native_method, AscendFusedMoEMethod):
            raise ValueError(
                "selected quantization method does not support expert offload; "
                "a supported Ascend quantized routed-expert scheme is required"
            )
        if getattr(moe_config, "ep_size", 1) > 1:
            scheme = native_method.quant_method
            if scheme.quant_type != QuantType.W8A8 or getattr(scheme, "act_quant_type", None) != torch.int8:
                raise ValueError("EP expert offload requires W8A8 Dynamic INT8")
        elif native_method.quant_method.quant_type not in (QuantType.W4A8MXFP, QuantType.W8A8MXFP):
            raise ValueError(
                f"expert offload supports only W4A8-MXFP and W8A8-MXFP; got {native_method.quant_method.quant_type}"
            )
        super().__init__(native_method.quant_method, moe_config)
        self.expert_offload_config = expert_offload_config

    def process_weights_after_loading(self, layer: torch.nn.Module) -> None:
        layer._expert_offload_binding.initialize_storage(layer)

    def apply(
        self,
        layer: torch.nn.Module,
        x: torch.Tensor,
        topk_weights: torch.Tensor,
        topk_ids: torch.Tensor,
        shared_experts=None,
        shared_experts_input: torch.Tensor | None = None,
    ) -> torch.Tensor:
        # EP dispatch consumes the original global routes and native expert map.
        if getattr(layer, "_ep_offload", None) is not None:
            return super().apply(layer, x, topk_weights, topk_ids, shared_experts, shared_experts_input)
        original_comm = _EXTRA_CTX.moe_comm_method
        try:
            execution_layer, physical_topk_ids, execution_weights, execution_comm = (
                layer._expert_offload_binding.prepare(layer, topk_ids, topk_weights)
            )
            _EXTRA_CTX.moe_comm_method = execution_comm
            return super().apply(
                layer=execution_layer,
                x=x,
                topk_weights=execution_weights,
                topk_ids=physical_topk_ids,
                shared_experts=shared_experts,
                shared_experts_input=shared_experts_input,
            )
        finally:
            _EXTRA_CTX.moe_comm_method = original_comm
