#!/bin/bash
# 评测入口：修改 CKPT_DIR / BASE_MODEL_DIR 后执行 bash eval/example.sh
set -euo pipefail

PROJECT_DIR=/workspace/Spec-RL
BENCHMARKS="amc23,math500,gsm8k,minerva_math,olympiadbench,mmlu_stem"

# WandB：在 https://wandb.ai/authorize 复制 API key（通常 40+ 字符，新版可能以 wandb_ 开头）
# export WANDB_API_KEY="你的完整key"
# 仅重新上传已有 eval_results（不重跑 GPU 评测）：
#   export WANDB_API_KEY="..."
#   bash eval/eval_math_nodes.sh --run_name "${CKPT_DIR}" --init_model "${BASE_MODEL_DIR}" \
#     --template qwen-boxed --tp_size 1 --just_wandb true --wandb_project demo-spec-rl \
#     --benchmarks amc23,math500,gsm8k,minerva_math,olympiadbench,mmlu_stem

# 训练产物目录（与 training_scripts 里 --checkpoint_path 一致，不要多写一层 spec-rl/）
# 静态 SPEC-RL:
# CKPT_DIR=/workspace/output/spec-rl-grpo-1.7b/spec-rl_deepmath_train_sample_6144_Qwen3-1.7B-base_max_response2048_batch128_rollout2_vllm_True_bias0.5
# 动态 SPEC-RL v1 (posdec0.01):
# CKPT_DIR=/workspace/output/spec-rl-dynamic-grpo-1.7b/spec-rl-dynamic_deepmath_train_sample_6144_Qwen3-1.7B-base_max_response2048_batch128_rollout2_vllm_True_bias0.5_dynlTrue_posdec0.01_entb1.0_entsp2.0
# 动态 SPEC-RL v2:
# CKPT_DIR=/workspace/output/spec-rl-dynamic-grpo-1.7b/spec-rl-dynamic_deepmath_train_sample_6144_Qwen3-1.7B-base_max_response2048_batch128_rollout2_vllm_True_bias0.5_dynlTrue_posdec2.0_entb1.0_entsp2.0_posnormTrue_warm0.15_mix0.3_lmax0.5
# 动态 SPEC-RL v3:
# CKPT_DIR=/workspace/output/spec-rl-dynamic-grpo-1.7b/spec-rl-dynamic_deepmath_train_sample_6144_Qwen3-1.7B-base_max_response2048_batch128_rollout2_vllm_True_bias0.5_dynlTrue_posdec2.0_entb1.5_entsp2.0_posnormTrue_warm0.15_absdec0.001_mix0.4_lmax0.5
# 动态 SPEC-RL v4:
# CKPT_DIR=/workspace/output/spec-rl-dynamic-grpo-1.7b/spec-rl-dynamic_deepmath_train_sample_6144_Qwen3-1.7B-base_max_response2048_batch128_rollout2_vllm_True_bias0.5_dynlTrue_posdec2.0_entb1.0_entsp2.0_posnormTrue_warm0.15_absdec0.0_mix0.3_lmax0.5_stepw40_stepmf0.3
# Vanilla:
CKPT_DIR=/workspace/output/vanilla-grpo-1.7b/spec-rl_deepmath_train_sample_6144_Qwen3-1.7B-base_max_response2048_batch128_rollout2_vllm

BASE_MODEL_DIR=/workspace/models/Qwen3-1.7B-base

# 只评测指定 step（逗号分隔）；留空则评测该目录下全部 global_step_*
SPECIFIC_STEPS=

# 仅在容器内 nvidia-smi 正常后再设置；默认用 0,1,2,3（按实际卡数修改）
export CUDA_VISIBLE_DEVICES=4,5,6,7

if ! nvidia-smi -L >/dev/null 2>&1; then
  echo "[FATAL] 容器内无法访问 GPU（nvidia-smi 失败）。"
  echo "请在宿主机执行 nvidia-smi 确认驱动正常，并用 docker run --gpus all 启动容器。"
  echo "详见 docs/DOCKER_QUICKSTART_ZH.md 第 10.5 节"
  exit 1
fi

if [ ! -d "${CKPT_DIR}" ]; then
  echo "[FATAL] CKPT_DIR 不存在: ${CKPT_DIR}"
  echo "请对照 ls /workspace/output/ 下实际目录名修改 CKPT_DIR"
  exit 1
fi

# VERL 默认只存 FSDP 分片 + tokenizer；eval 前需合并为完整 HF 权重
if [ -n "${SPECIFIC_STEPS}" ]; then
  bash "${PROJECT_DIR}/eval/merge_fsdp_ckpt.sh" "${CKPT_DIR}" "${SPECIFIC_STEPS}"
else
  bash "${PROJECT_DIR}/eval/merge_fsdp_ckpt.sh" "${CKPT_DIR}"
fi

# 先合并 checkpoint（依赖 VERL/Hydra），再安装 eval 专用包（latex2sympy 会升级 antlr4）
cd "${PROJECT_DIR}/eval/simplelr_math_eval"

pip install pebble
# latex2sympy 需要 antlr4 4.11；与 VERL 的 4.9.* 冲突，仅在 math eval 阶段临时安装
pip install -q 'antlr4-python3-runtime==4.11.1'
cd latex2sympy
pip install -e .
cd ..
pip install word2number timeout_decorator jieba matplotlib sympy==1.13.1

EVAL_ARGS=(
  --run_name "${CKPT_DIR}"
  --init_model "${BASE_MODEL_DIR}"
  --template qwen-boxed
  --tp_size 1
  --add_step_0 false
  --temperature 1.0
  --top_p 0.95
  --max_tokens 16000
  --benchmarks "${BENCHMARKS}"
  --n_sampling 1
  --wandb_project demo-spec-rl
)
if [ -n "${SPECIFIC_STEPS}" ]; then
  EVAL_ARGS+=(--specific_steps "${SPECIFIC_STEPS}")
fi

bash "${PROJECT_DIR}/eval/eval_math_nodes.sh" "${EVAL_ARGS[@]}"

# 若 GPU 评测已完成但 CSV 只有一行，可单独重跑汇总：
#   CKPT_DIR="${CKPT_DIR}" BASE_MODEL_DIR="${BASE_MODEL_DIR}" bash "${PROJECT_DIR}/eval/collect_only.sh"

# 评测依赖 latex2sympy（antlr4 4.11）；恢复 4.9.3 以免下次训练 import omegaconf 失败
# shellcheck disable=SC1091
source "${PROJECT_DIR}/eval/fix_antlr_for_verl.sh"
fix_antlr_for_verl