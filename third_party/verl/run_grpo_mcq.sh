#!/usr/bin/env bash
set -xeu

# 安装 verl（当前目录）
pip install --no-deps -e .

# 训练数据和验证数据（直接读取共享存储）
train_path='["/data/verl_sft_data/data/mcq_verl_format/Cambrian7M_train.parquet","/data/verl_sft_data/data/mcq_verl_format/Vlaser_train.parquet","/data/verl_sft_data/data/mcq_verl_format/VST500K_train.parquet"]'
test_path='["/data/verl_sft_data/eval/CV-Bench-3D_500.parquet","/data/verl_sft_data/eval/CV-Bench-2D_500.parquet","/data/verl_sft_data/eval/ERQA_400.parquet","/data/verl_sft_data/eval/EmbSpatialBench_500.parquet","/data/verl_sft_data/eval/MMSIBench_wo_circular_500.parquet","/data/verl_sft_data/eval/3DSRBench_500.parquet","/data/verl_sft_data/eval/ViewSpatialBench_500.parquet"]'

# 起点模型
MODEL_BASE="${MODEL_BASE:-/data/models/Qwen3.5-2B}"

# 项目/实验名称
PROJECT_NAME="DEFT-RLVR"
EXPR_NAME="$(basename "${MODEL_BASE}")-GRPO_MCQ_500"

# 实验产物输出路径
RUN_DIR="${RUN_DIR:-$PWD/outputs}"
mkdir -p "${RUN_DIR}"
DEFAULT_LOCAL_DIR="${RUN_DIR}/checkpoints/${PROJECT_NAME}/${EXPR_NAME}"
ROLLOUT_DATA_DIR="${RUN_DIR}/log/${PROJECT_NAME}/${EXPR_NAME}/rollout"
VALIDATION_DATA_DIR="${RUN_DIR}/log/${PROJECT_NAME}/${EXPR_NAME}/validation"
export TENSORBOARD_DIR="${RUN_DIR}/tensorboard_log/${PROJECT_NAME}/${EXPR_NAME}"

# 生成参数
max_prompt_length=40960
max_response_length=4096
temperature=1.0
top_p=1.0
top_k=-1
val_top_p=0.7
n=8
val_n=1

# 算法参数
train_batch_size=128
train_mini_batch_size=32
loss_mode=vanilla
clip_ratio_low=0.2
clip_ratio_high=0.28
clip_ratio_c=3.0
entropy_coeff=0
grad_clip=1.0
loss_agg_mode=token-mean
use_kl_in_reward=False
kl_coef=0.001
use_kl_loss=False
kl_loss_coef=0.001

# 工程参数 - 适配单机 16 卡
rollout_tp=1
train_sp=1
fsdp_size=16
use_dynamic_bsz=False
micro_batch_size_per_gpu=1
max_token_len=$((max_prompt_length + max_response_length))
actor_ppo_max_token_len=$(( max_token_len / train_sp ))
infer_ppo_max_token_len=$(( max_token_len / train_sp ))
rollout_max_num_batched_tokens=${max_token_len}
offload=True
nnodes=1
num_gpus=16

python3 -m verl.trainer.main_ppo \
    algorithm.adv_estimator=grpo \
    actor_rollout_ref.actor.policy_loss.loss_mode=${loss_mode} \
    algorithm.use_kl_in_reward=${use_kl_in_reward} \
    algorithm.kl_ctrl.kl_coef=${kl_coef} \
    data.train_files=${train_path} \
    data.val_files=${test_path} \
    data.train_batch_size=${train_batch_size} \
    data.max_prompt_length=${max_prompt_length} \
    data.max_response_length=${max_response_length} \
    data.filter_overlong_prompts=True \
    data.truncation='error' \
    data.image_key=images \
    actor_rollout_ref.model.path=${MODEL_BASE} \
    actor_rollout_ref.actor.optim.lr=1e-6 \
    actor_rollout_ref.model.use_remove_padding=True \
    actor_rollout_ref.model.use_fused_kernels=False \
    actor_rollout_ref.model.enable_gradient_checkpointing=True \
    actor_rollout_ref.actor.ppo_mini_batch_size=${train_mini_batch_size} \
    actor_rollout_ref.actor.ppo_micro_batch_size_per_gpu=${micro_batch_size_per_gpu} \
    actor_rollout_ref.actor.use_dynamic_bsz=${use_dynamic_bsz} \
    actor_rollout_ref.actor.ppo_max_token_len_per_gpu=${actor_ppo_max_token_len} \
    actor_rollout_ref.actor.use_kl_loss=${use_kl_loss} \
    actor_rollout_ref.actor.kl_loss_coef=${kl_loss_coef} \
    actor_rollout_ref.actor.clip_ratio_low=${clip_ratio_low} \
    actor_rollout_ref.actor.clip_ratio_high=${clip_ratio_high} \
    actor_rollout_ref.actor.clip_ratio_c=${clip_ratio_c} \
    actor_rollout_ref.actor.entropy_coeff=${entropy_coeff} \
    actor_rollout_ref.actor.grad_clip=${grad_clip} \
    actor_rollout_ref.actor.loss_agg_mode=${loss_agg_mode} \
    actor_rollout_ref.actor.fsdp_config.param_offload=${offload} \
    actor_rollout_ref.actor.fsdp_config.optimizer_offload=${offload} \
    actor_rollout_ref.actor.fsdp_config.fsdp_size=${fsdp_size} \
    actor_rollout_ref.rollout.tensor_model_parallel_size=${rollout_tp} \
    actor_rollout_ref.actor.ulysses_sequence_parallel_size=${train_sp} \
    actor_rollout_ref.ref.ulysses_sequence_parallel_size=${train_sp} \
    actor_rollout_ref.rollout.name=vllm \
    +actor_rollout_ref.rollout.engine_kwargs.vllm.mm_processor_cache_gb=0 \
    actor_rollout_ref.rollout.checkpoint_engine.update_weights_bucket_megabytes=6144 \
    actor_rollout_ref.rollout.gpu_memory_utilization=0.8 \
    actor_rollout_ref.rollout.enable_chunked_prefill=True \
    actor_rollout_ref.rollout.enforce_eager=False \
    actor_rollout_ref.rollout.free_cache_engine=True \
    actor_rollout_ref.rollout.log_prob_micro_batch_size_per_gpu=${micro_batch_size_per_gpu} \
    actor_rollout_ref.rollout.log_prob_use_dynamic_bsz=${use_dynamic_bsz} \
    actor_rollout_ref.rollout.log_prob_max_token_len_per_gpu=${infer_ppo_max_token_len} \
    actor_rollout_ref.rollout.max_num_batched_tokens=${rollout_max_num_batched_tokens} \
    actor_rollout_ref.rollout.temperature=${temperature} \
    actor_rollout_ref.rollout.top_p=${top_p} \
    actor_rollout_ref.rollout.top_k=${top_k} \
    actor_rollout_ref.rollout.val_kwargs.temperature=${temperature} \
    actor_rollout_ref.rollout.val_kwargs.top_p=${val_top_p} \
    actor_rollout_ref.rollout.val_kwargs.top_k=${top_k} \
    actor_rollout_ref.rollout.val_kwargs.do_sample=True \
    actor_rollout_ref.rollout.val_kwargs.n=${val_n} \
    actor_rollout_ref.rollout.n=${n} \
    actor_rollout_ref.ref.log_prob_micro_batch_size_per_gpu=${micro_batch_size_per_gpu} \
    actor_rollout_ref.ref.log_prob_use_dynamic_bsz=${use_dynamic_bsz} \
    actor_rollout_ref.ref.log_prob_max_token_len_per_gpu=${infer_ppo_max_token_len} \
    actor_rollout_ref.ref.fsdp_config.param_offload=${offload} \
    actor_rollout_ref.ref.fsdp_config.fsdp_size=${fsdp_size} \
    trainer.critic_warmup=0 \
    trainer.logger='["console","tensorboard"]' \
    trainer.project_name=${PROJECT_NAME} \
    trainer.experiment_name=${EXPR_NAME} \
    trainer.default_local_dir=${DEFAULT_LOCAL_DIR} \
    trainer.rollout_data_dir=${ROLLOUT_DATA_DIR} \
    trainer.validation_data_dir=${VALIDATION_DATA_DIR} \
    +ray_kwargs.ray_init.runtime_env.env_vars.TENSORBOARD_DIR=${TENSORBOARD_DIR} \
    trainer.n_gpus_per_node=${num_gpus} \
    trainer.nnodes=${nnodes} \
    trainer.save_freq=20 \
    trainer.test_freq=5 \
    trainer.total_epochs=100
