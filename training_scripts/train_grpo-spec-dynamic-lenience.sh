set -x

export VLLM_ATTENTION_BACKEND=XFORMERS
export HYDRA_FULL_ERROR=1

export RUN_NAME=spec-rl-dynamic
export DATA_PATH=${WORKING_DIR}/data
export LOG_PATH=${WORKING_DIR}/logs
mkdir -p $LOG_PATH

TRAINER_LOGGER="['console']"
if [[ -n "${WANDB_API_KEY:-}" ]]; then
  TRAINER_LOGGER="['console','wandb']"
fi


# Default values (SPEC-RL with dynamic lenience l_t = f(t, H(y_t)))
PROJECT_NAME=verl-0.5-train
TRAIN_FILE_NAME=train
TRAIN_BATCH_SIZE=1024
MAX_PROMPT_LENGTH=1024
MAX_RESPONSE_LENGTH=4096
LEARNING_RATE=5e-7
PPO_MINI_BATCH_SIZE=256
PPO_MICRO_BATCH_SIZE=2
KL_LOSS_COEF=0.0001
KL_COEF=0.001
ENTROPY_COEFFIENT=0.001
KL_LOSS_TYPE="low_var_kl"
LOG_PROB_MICRO_BATCH_SIZE_PER_GPU=16
ROLLOUT_N=8
ROLLOUT_NAME=vllm
ROLLOUT_GPU_MEMORY_UTIL=0.7
ROLLOUT_TENSOR_MODEL_PARALLEL_SIZE=2
TOTAL_EPOCHS=15
TOTAL_STEPS=110
DATASET_NAME=simplelr_math_35
MODEL_NAME=Qwen2.5-Math-7B
SAVE_FREQ=10
TEST_FREQ=10
NUM_GPU=8
REWARD_FN_PATH=${WORKING_DIR}/custom_reward/verl_math_verify.py
MODEL_PATH=/workspace/models
CHECKPOINT_PATH=/workspace/output/spec-rl-dynamic-grpo-1.7b
SPEC_DECODING=True
BIAS=0.5
SPEC_DYNAMIC_LENIENCE=True
# v4 默认 = 已验证的 v2 token 级公式（v3 的额外收紧经评测有害，已回退）+ 训练步退火
SPEC_LENIENCE_POS_DECAY=2.0          # 归一化位置 tau∈[0,1] 衰减率（pos_normalize=True 建议 1~4）
SPEC_LENIENCE_ENTROPY_BETA=1.0       # 自适应归一化熵的惩罚强度（回退到 v2）
SPEC_LENIENCE_ENTROPY_SPIKE_BETA=2.0 # 熵相对因果基线突增的惩罚强度
SPEC_LENIENCE_POS_NORMALIZE=True     # 位置按每条响应长度归一化（长度无关）
SPEC_LENIENCE_POS_WARMUP=0.15        # 前 15% 位置线性 ramp，抑制“最早期最宽容”
SPEC_LENIENCE_POS_ABS_DECAY=0.0      # 关闭绝对衰减（v3 实测伤 amc23，回退）
SPEC_LENIENCE_ENTROPY_NORM=0         # 熵归一化常数；0/null=按 batch 均值自适应（如设 log(vocab)）
SPEC_LENIENCE_STATIC_MIX=0.3         # 与静态 l_base 混合权重
SPEC_LENIENCE_MAX=0.5                # l_t 上限（建议 ≤ bias，避免任何位置比静态更宽容）
# v4 新增：训练步退火（正交于 token 级公式），治 v2 前中期收敛慢
SPEC_LENIENCE_STEP_WARMUP=40         # 前 W 步 l_base 线性升到满值；0=关闭
SPEC_LENIENCE_STEP_MIN_FRAC=0.3      # 起始 l_base 比例（step0 时 l_base*该值；早期少复用）


generate_suffix() {
  local suffix=""
  local dataset_provided=false
  local model_provided=false
  local suffix_provided=false

  while [[ "$#" -gt 0 ]]; do
    case $1 in
      --train_batch_size) suffix+="_batch$2"; shift 2 ;;
      --val_batch_size) suffix+="_valbatch$2"; shift 2 ;;
      --max_prompt_length) suffix+="_max_prompt$2"; shift 2 ;;
      --max_response_length) suffix+="_max_response$2"; shift 2 ;;
      --learning_rate) suffix+="_lr$2"; shift 2 ;;
      --ppo_mini_batch_size) suffix+="_ppomini$2"; shift 2 ;;
      --kl_loss_coef) suffix+="_klcoef$2"; shift 2 ;;
      --entropy_coeffient) suffix+="_entcoef$2"; shift 2 ;;
      --clip_ratio) suffix+="_clipratio$2"; shift 2 ;;
      --kl_loss_type) suffix+="_kltype$2"; shift 2 ;;
      --temperature) suffix+="_temp$2"; shift 2 ;;
      --log_prob_micro_batch_size) suffix+="_logprobbatch$2"; shift 2 ;;
      --rollout_n) suffix+="_rollout$2"; shift 2 ;;
      --rollout_name) suffix+="_$2"; shift 2 ;;
      --kl_coef) suffix+="_klcontrol$2"; shift 2 ;;
      --dataset_name) suffix+="_$2"; dataset_provided=true; shift 2 ;;
      --model_name) model_name_sanitized=$(echo "$2" | tr '/' '_'); suffix+="_$model_name_sanitized"; model_provided=true; shift 2 ;;
      --remove_clip) suffix+="_remove_clip$2"; shift 2 ;;
      --train_file_name) suffix+="_$2"; shift 2 ;;
      --spec_decoding) suffix+="_$2"; shift 2 ;;
      --bias) suffix+="_bias$2"; shift 2 ;;
      --spec_dynamic_lenience) suffix+="_dynl$2"; shift 2 ;;
      --spec_lenience_pos_decay) suffix+="_posdec$2"; shift 2 ;;
      --spec_lenience_entropy_beta) suffix+="_entb$2"; shift 2 ;;
      --spec_lenience_entropy_spike_beta) suffix+="_entsp$2"; shift 2 ;;
      --spec_lenience_pos_normalize) suffix+="_posnorm$2"; shift 2 ;;
      --spec_lenience_pos_warmup) suffix+="_warm$2"; shift 2 ;;
      --spec_lenience_pos_abs_decay) suffix+="_absdec$2"; shift 2 ;;
      --spec_lenience_static_mix) suffix+="_mix$2"; shift 2 ;;
      --spec_lenience_max) suffix+="_lmax$2"; shift 2 ;;
      --spec_lenience_step_warmup) suffix+="_stepw$2"; shift 2 ;;
      --spec_lenience_step_min_frac) suffix+="_stepmf$2"; shift 2 ;;
      --suffix) input_suffix="$2"; suffix_provided=true; shift 2 ;;
      *) shift ;;
    esac
  done

  if [ "$dataset_provided" = false ]; then
    suffix+="_$DATASET_NAME"
  fi

  if [ "$model_provided" = false ]; then
    model_name_sanitized=$(echo "$MODEL_NAME" | tr '/' '_')
    suffix+="_$model_name_sanitized"
  fi

  if [ "$suffix_provided" = true ]; then
    suffix+="_$input_suffix"
  fi
  
  echo "$suffix"
}

echo "Arguments received: $@"


SUFFIX=$(generate_suffix "$@")
RUN_NAME="$RUN_NAME$SUFFIX"
LOG_FILE_PATH="$LOG_PATH/$RUN_NAME.log"


# Parse named arguments
while [[ "$#" -gt 0 ]]; do
  echo "Processing: $1"
  case "$1" in
    --train_batch_size) TRAIN_BATCH_SIZE="$2"; shift 2 ;;
    --max_prompt_length) MAX_PROMPT_LENGTH="$2"; shift 2 ;;
    --max_response_length) MAX_RESPONSE_LENGTH="$2"; shift 2 ;;
    --learning_rate) LEARNING_RATE="$2"; shift 2 ;;
    --ppo_mini_batch_size) PPO_MINI_BATCH_SIZE="$2"; shift 2 ;;
    --ppo_micro_batch_size) PPO_MICRO_BATCH_SIZE="$2"; shift 2 ;;
    --kl_loss_coef) KL_LOSS_COEF="$2"; shift 2 ;;
    --entropy_coeffient) ENTROPY_COEFFIENT="$2"; shift 2 ;;
    --kl_loss_type) KL_LOSS_TYPE="$2"; shift 2 ;;
    --rollout_n) ROLLOUT_N="$2"; shift 2 ;;
    --rollout_name) ROLLOUT_NAME="$2"; shift 2 ;;
    --rollout_gpu_memory_util) ROLLOUT_GPU_MEMORY_UTIL="$2"; shift 2 ;;
    --rollout_tp) ROLLOUT_TENSOR_MODEL_PARALLEL_SIZE="$2"; shift 2 ;;
    --kl_coef) KL_COEF="$2"; shift 2 ;;
    --total_epochs) TOTAL_EPOCHS="$2"; shift 2 ;;
    --total_steps) TOTAL_STEPS="$2"; shift 2 ;;
    --dataset_name) DATASET_NAME="$2"; shift 2 ;;
    --model_path) MODEL_PATH="$2"; shift 2 ;;
    --model_name) MODEL_NAME="$2"; shift 2 ;;
    --save_freq) SAVE_FREQ="$2"; shift 2 ;;
    --test_freq) TEST_FREQ="$2"; shift 2 ;;
    --train_file_name) TRAIN_FILE_NAME="$2"; shift 2 ;;
    --num_gpu) NUM_GPU="$2"; shift 2 ;;
    --project_name) PROJECT_NAME="$2"; shift 2 ;;
    --checkpoint_path) CHECKPOINT_PATH="$2"; shift 2 ;;
    --spec_decoding) SPEC_DECODING="$2"; shift 2 ;;
    --bias) BIAS="$2"; shift 2 ;;
    --spec_dynamic_lenience) SPEC_DYNAMIC_LENIENCE="$2"; shift 2 ;;
    --spec_lenience_pos_decay) SPEC_LENIENCE_POS_DECAY="$2"; shift 2 ;;
    --spec_lenience_entropy_beta) SPEC_LENIENCE_ENTROPY_BETA="$2"; shift 2 ;;
    --spec_lenience_entropy_spike_beta) SPEC_LENIENCE_ENTROPY_SPIKE_BETA="$2"; shift 2 ;;
    --spec_lenience_pos_normalize) SPEC_LENIENCE_POS_NORMALIZE="$2"; shift 2 ;;
    --spec_lenience_pos_warmup) SPEC_LENIENCE_POS_WARMUP="$2"; shift 2 ;;
    --spec_lenience_pos_abs_decay) SPEC_LENIENCE_POS_ABS_DECAY="$2"; shift 2 ;;
    --spec_lenience_entropy_norm) SPEC_LENIENCE_ENTROPY_NORM="$2"; shift 2 ;;
    --spec_lenience_static_mix) SPEC_LENIENCE_STATIC_MIX="$2"; shift 2 ;;
    --spec_lenience_max) SPEC_LENIENCE_MAX="$2"; shift 2 ;;
    --spec_lenience_step_warmup) SPEC_LENIENCE_STEP_WARMUP="$2"; shift 2 ;;
    --spec_lenience_step_min_frac) SPEC_LENIENCE_STEP_MIN_FRAC="$2"; shift 2 ;;
    --suffix) SUFFIX="$2"; shift 2 ;;
    *)
      echo "Unknown option: $1"
      exit 1
      ;;
  esac
done


echo "Training with the following parameters:"
echo "Train File Name: $TRAIN_FILE_NAME.parquet"
echo "Train Batch Size: $TRAIN_BATCH_SIZE"
echo "Max Prompt Length: $MAX_PROMPT_LENGTH" 
echo "Max Response Length: $MAX_RESPONSE_LENGTH" 
echo "Learning Rate: $LEARNING_RATE" 
echo "PPO Mini Batch Size: $PPO_MINI_BATCH_SIZE" 
echo "PPO Micro Batch Size: $PPO_MICRO_BATCH_SIZE" 
echo "KL Loss Coefficient: $KL_LOSS_COEF" 
echo "KL Loss Type: $KL_LOSS_TYPE" 
echo "Rollout N: $ROLLOUT_N" 
echo "KL Coefficient: $KL_COEF" 
echo "Total Epochs: $TOTAL_EPOCHS"
echo "Total Training Steps: $TOTAL_STEPS"
echo "Dataset Name: $DATASET_NAME"
echo "Model Name: $MODEL_NAME"
echo "Log File Path: $LOG_FILE_PATH"
echo "Rollout Name: $ROLLOUT_NAME"
echo "Num GPU: $NUM_GPU"
echo "Checkpoint Path: $CHECKPOINT_PATH"
echo "Spec Decoding: $SPEC_DECODING"
echo "Spec Bias (l_base): $BIAS"
echo "Spec Dynamic Lenience: $SPEC_DYNAMIC_LENIENCE"
echo "Spec Lenience Pos Decay: $SPEC_LENIENCE_POS_DECAY"
echo "Spec Lenience Entropy Beta: $SPEC_LENIENCE_ENTROPY_BETA"
echo "Spec Lenience Entropy Spike Beta: $SPEC_LENIENCE_ENTROPY_SPIKE_BETA"
echo "Spec Lenience Pos Normalize: $SPEC_LENIENCE_POS_NORMALIZE"
echo "Spec Lenience Pos Warmup: $SPEC_LENIENCE_POS_WARMUP"
echo "Spec Lenience Pos Abs Decay: $SPEC_LENIENCE_POS_ABS_DECAY"
echo "Spec Lenience Entropy Norm: $SPEC_LENIENCE_ENTROPY_NORM"
echo "Spec Lenience Static Mix: $SPEC_LENIENCE_STATIC_MIX"
echo "Spec Lenience Max: $SPEC_LENIENCE_MAX"
echo "Spec Lenience Step Warmup: $SPEC_LENIENCE_STEP_WARMUP"
echo "Spec Lenience Step Min Frac: $SPEC_LENIENCE_STEP_MIN_FRAC"

mkdir -p $CHECKPOINT_PATH
mkdir -p $CHECKPOINT_PATH/$RUN_NAME

export RAY_memory_usage_threshold=0.99

# 若先跑过 eval（latex2sympy 会把 antlr4 升到 4.11），需恢复 4.9.3 才能启动 VERL
_VERL_ROOT="${WORKING_DIR:-/workspace/Spec-RL}"
# shellcheck disable=SC1091
source "${_VERL_ROOT}/eval/fix_antlr_for_verl.sh"
fix_antlr_for_verl

python3 -m verl.trainer.main_ppo \
    algorithm.adv_estimator=grpo \
    data.train_files=$DATA_PATH/$DATASET_NAME/$TRAIN_FILE_NAME.parquet \
    data.val_files=$DATA_PATH/$DATASET_NAME/test.parquet \
    data.train_batch_size=$TRAIN_BATCH_SIZE \
    data.max_prompt_length=$MAX_PROMPT_LENGTH \
    data.max_response_length=$MAX_RESPONSE_LENGTH \
    data.filter_overlong_prompts=True \
    data.shuffle=False \
    data.truncation='error' \
    actor_rollout_ref.model.path=$MODEL_PATH/$MODEL_NAME \
    actor_rollout_ref.actor.optim.lr=$LEARNING_RATE \
    actor_rollout_ref.model.use_remove_padding=True \
    actor_rollout_ref.actor.ppo_mini_batch_size=$PPO_MINI_BATCH_SIZE \
    actor_rollout_ref.actor.ppo_micro_batch_size_per_gpu=$PPO_MICRO_BATCH_SIZE \
    actor_rollout_ref.actor.use_kl_loss=True \
    actor_rollout_ref.actor.use_dynamic_bsz=True \
    actor_rollout_ref.ref.log_prob_use_dynamic_bsz=True \
    actor_rollout_ref.rollout.log_prob_use_dynamic_bsz=True \
    actor_rollout_ref.actor.kl_loss_coef=$KL_LOSS_COEF \
    actor_rollout_ref.actor.kl_loss_type=$KL_LOSS_TYPE \
    actor_rollout_ref.actor.entropy_coeff=$ENTROPY_COEFFIENT \
    actor_rollout_ref.model.enable_gradient_checkpointing=True \
    actor_rollout_ref.actor.fsdp_config.param_offload=False \
    actor_rollout_ref.actor.fsdp_config.optimizer_offload=False \
    actor_rollout_ref.rollout.log_prob_micro_batch_size_per_gpu=$LOG_PROB_MICRO_BATCH_SIZE_PER_GPU \
    actor_rollout_ref.rollout.tensor_model_parallel_size=$ROLLOUT_TENSOR_MODEL_PARALLEL_SIZE \
    actor_rollout_ref.rollout.name=$ROLLOUT_NAME \
    actor_rollout_ref.rollout.gpu_memory_utilization=$ROLLOUT_GPU_MEMORY_UTIL \
    actor_rollout_ref.rollout.n=$ROLLOUT_N \
    actor_rollout_ref.ref.log_prob_micro_batch_size_per_gpu=$LOG_PROB_MICRO_BATCH_SIZE_PER_GPU \
    actor_rollout_ref.ref.fsdp_config.param_offload=True \
    algorithm.kl_ctrl.kl_coef=$KL_COEF \
    custom_reward_function.path=$REWARD_FN_PATH \
    trainer.critic_warmup=0 \
    trainer.val_before_train=False \
    trainer.logger=$TRAINER_LOGGER \
    trainer.project_name=$PROJECT_NAME \
    trainer.experiment_name=$RUN_NAME \
    +trainer.spec_decoding=$SPEC_DECODING \
    +trainer.spec_bias=$BIAS \
    +trainer.spec_dynamic_lenience=$SPEC_DYNAMIC_LENIENCE \
    +trainer.spec_lenience_pos_decay=$SPEC_LENIENCE_POS_DECAY \
    +trainer.spec_lenience_entropy_beta=$SPEC_LENIENCE_ENTROPY_BETA \
    +trainer.spec_lenience_entropy_spike_beta=$SPEC_LENIENCE_ENTROPY_SPIKE_BETA \
    +trainer.spec_lenience_pos_normalize=$SPEC_LENIENCE_POS_NORMALIZE \
    +trainer.spec_lenience_pos_warmup=$SPEC_LENIENCE_POS_WARMUP \
    +trainer.spec_lenience_pos_abs_decay=$SPEC_LENIENCE_POS_ABS_DECAY \
    +trainer.spec_lenience_entropy_norm=$SPEC_LENIENCE_ENTROPY_NORM \
    +trainer.spec_lenience_static_mix=$SPEC_LENIENCE_STATIC_MIX \
    +trainer.spec_lenience_max=$SPEC_LENIENCE_MAX \
    +trainer.spec_lenience_step_warmup=$SPEC_LENIENCE_STEP_WARMUP \
    +trainer.spec_lenience_step_min_frac=$SPEC_LENIENCE_STEP_MIN_FRAC \
    trainer.rollout_data_dir=$WORKING_DIR/rollouts/$RUN_NAME \
    trainer.n_gpus_per_node=$NUM_GPU \
    trainer.nnodes=1 \
    trainer.save_freq=$SAVE_FREQ \
    trainer.test_freq=$TEST_FREQ \
    trainer.default_local_dir=$CHECKPOINT_PATH/$RUN_NAME \
    trainer.total_training_steps=$TOTAL_STEPS \
    trainer.total_epochs=$TOTAL_EPOCHS 2>&1 | tee -a $LOG_FILE_PATH
