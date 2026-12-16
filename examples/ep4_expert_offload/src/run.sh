#!/bin/bash
set -eu
cd "$(dirname "$0")/.."
export P4_MODEL="${P4_MODEL:-/data/models/DeepSeek-V4-Flash-0731-w8a8}"
export P4_RUN="$PWD/runs/${1:?expected unique run id}"
mkdir "$P4_RUN"
exec > "$P4_RUN/engine.log" 2>&1
export OMP_NUM_THREADS=6 HCCL_BUFFSIZE=256 TASK_QUEUE_ENABLE=1 HCCL_OP_EXPANSION_MODE=AIV
export HCCL_DETERMINISTIC=true LCCL_DETERMINISTIC=1 ATB_MATMUL_SHUFFLE_K_ENABLE=0 ATB_LLM_LCOC_ENABLE=0
export PYTORCH_NPU_ALLOC_CONF=expandable_segments:True
export HF_HUB_OFFLINE=1 VLLM_WORKER_MULTIPROC_METHOD=spawn VLLM_ENGINE_READY_TIMEOUT_S=1800
export PYTHONPATH="$PWD/overlay:$PWD/src:${PYTHONPATH:-}"
export PYTHONUNBUFFERED=1
python src/stage.py
exec python src/run.py
