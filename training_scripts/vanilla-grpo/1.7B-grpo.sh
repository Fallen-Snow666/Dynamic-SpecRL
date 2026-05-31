#!/bin/bash

PROJECT_DIR=/workspace/Spec-RL
MODEL_PATH=/workspace/models
SAVE_PATH=/workspace/output/vanilla-grpo-1.7b
PROJECT_NAME=spec-rl-vanilla

# for vllm 0.9.1: uncomment to fix oov issue
if command -v sudo >/dev/null 2>&1; then
  sudo bash ${PROJECT_DIR}/training_scripts/fix_vllm_oov.sh ${PROJECT_DIR}
else
  bash ${PROJECT_DIR}/training_scripts/fix_vllm_oov.sh ${PROJECT_DIR}
fi

cd ${PROJECT_DIR}
export WORKING_DIR=${PROJECT_DIR}

# vLLM 与 expandable_segments 不兼容，若 docker run 设置了该变量需取消
unset PYTORCH_CUDA_ALLOC_CONF


bash ${PROJECT_DIR}/training_scripts/train_grpo.sh \
    --dataset_name deepmath \
    --train_file_name train_sample_6144 \
    --model_name Qwen3-1.7B-base \
    --num_gpu 4 \
    --model_path ${MODEL_PATH} \
    --max_response_length 2048 \
    --train_batch_size 128 \
    --rollout_n 2 \
    --rollout_gpu_memory_util 0.5 \
    --rollout_tp 1 \
    --total_epochs 20 \
    --total_steps 100 \
    --rollout_name vllm \
    --save_freq 10 \
    --checkpoint_path ${SAVE_PATH} \
    --project_name ${PROJECT_NAME}