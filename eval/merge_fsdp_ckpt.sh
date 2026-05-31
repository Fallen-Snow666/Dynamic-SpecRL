#!/bin/bash
# 将 VERL FSDP checkpoint 合并为 HuggingFace 权重，供 vLLM eval 使用。
#
# 用法:
#   bash eval/merge_fsdp_ckpt.sh <CKPT_RUN_DIR> [STEP]
# 例:
#   bash eval/merge_fsdp_ckpt.sh \
#     /workspace/output/spec-rl-grpo-1.7b/spec-rl_deepmath_... 100

set -euo pipefail

PROJECT_DIR="${PROJECT_DIR:-/workspace/Spec-RL}"
CKPT_RUN_DIR="${1:?CKPT_RUN_DIR required}"
STEP="${2:-}"

# shellcheck source=fix_antlr_for_verl.sh
source "${PROJECT_DIR}/eval/fix_antlr_for_verl.sh"

merge_one_step() {
  local step_dir="$1"
  local actor_dir="${step_dir}/actor"
  local hf_dir="${actor_dir}/huggingface"

  if [ ! -d "${actor_dir}" ]; then
    echo "[SKIP] 无 actor 目录: ${actor_dir}"
    return 0
  fi

  if [ ! -f "${actor_dir}/fsdp_config.json" ]; then
    echo "[SKIP] 非 FSDP checkpoint（缺少 fsdp_config.json）: ${actor_dir}"
    return 0
  fi

  # 已有完整 HF 权重则跳过
  if compgen -G "${hf_dir}/model*.safetensors" >/dev/null 2>&1 || \
     compgen -G "${hf_dir}/*.safetensors" >/dev/null 2>&1 || \
     [ -f "${hf_dir}/pytorch_model.bin" ]; then
    echo "[OK] 已有 HF 权重: ${hf_dir}"
    return 0
  fi

  echo "[MERGE] FSDP -> HuggingFace: ${actor_dir}"
  mkdir -p "${hf_dir}"
  cd "${PROJECT_DIR}"
  fix_antlr_for_verl
  python3 -m verl.model_merger merge \
    --backend fsdp \
    --local_dir "${actor_dir}" \
    --target_dir "${hf_dir}" \
    --trust-remote-code
  echo "[DONE] ${hf_dir}"
}

if [ -n "${STEP}" ]; then
  merge_one_step "${CKPT_RUN_DIR}/global_step_${STEP}"
else
  shopt -s nullglob
  for step_dir in "${CKPT_RUN_DIR}"/global_step_*; do
    merge_one_step "${step_dir}"
  done
fi
