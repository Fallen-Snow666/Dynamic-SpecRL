#!/bin/bash
# 仅汇总已有 global_step_*/**/*metrics.json，不重跑 GPU 评测。
# 用法:
#   CKPT_DIR=/workspace/output/.../spec-rl-dynamic_... \
#   BASE_MODEL_DIR=/workspace/models/Qwen3-1.7B-base \
#   bash eval/collect_only.sh

set -euo pipefail

PROJECT_DIR="${PROJECT_DIR:-/workspace/Spec-RL}"
CKPT_DIR=/workspace/output/spec-rl-dynamic-grpo-1.7b/spec-rl-dynamic_deepmath_train_sample_6144_Qwen3-1.7B-base_max_response2048_batch128_rollout2_vllm_True_bias0.5_dynlTrue_posdec0.01_entb1.0_entsp2.0
BASE_MODEL_DIR=/workspace/models/Qwen3-1.7B-base
BENCHMARKS="${BENCHMARKS:-amc23,math500,gsm8k,minerva_math,olympiadbench,mmlu_stem}"
WANDB_PROJECT="${WANDB_PROJECT:-demo-spec-rl}"

EVAL_RESULTS_DIR="${CKPT_DIR}/eval_results"
if [ ! -d "${EVAL_RESULTS_DIR}" ]; then
  echo "[FATAL] 不存在: ${EVAL_RESULTS_DIR}"
  exit 1
fi

COLLECT_ARGS=(
  --base_dir "${EVAL_RESULTS_DIR}"
  --model_name "${BASE_MODEL_DIR}"
  --wandb_project "${WANDB_PROJECT}"
  --wandb_run_name "${CKPT_DIR}"
  --temperature -1
  --benchmarks "${BENCHMARKS}"
)
if [ -n "${WANDB_API_KEY:-}" ] && [ "${WANDB_API_KEY}" != "TO_BE_FILLED" ]; then
  COLLECT_ARGS+=(--use_wandb --wandb_api_key "${WANDB_API_KEY}")
fi

echo "[INFO] 汇总目录: ${EVAL_RESULTS_DIR}"
python3 "${PROJECT_DIR}/eval/simplelr_math_eval/sh/collect_results.py" "${COLLECT_ARGS[@]}"
echo "[DONE] CSV: ${EVAL_RESULTS_DIR}/eval_results.csv"
echo "[DONE] 图表: ${EVAL_RESULTS_DIR}/plots/"
