#!/usr/bin/env bash
# 因果 MCQ two-turn 盲选 GRPO RL: 冷启动 ep2(S62) 起点, two-turn blind agent-loop,
# reward=格式对且FINAL_CHOICE==oracle则1否则0, GRPO 标量 advantage 回传 turn-1。
# 基于 grpo_qwen3vl8b_vl_unified_mix_smoke.sh 改: 起点ckpt/agent-loop配置/reward/数据/长度。
set -xeu

WORKSPACE=${PROJECT_ROOT}
REPO_ROOT="${AUTOVLA_REPO:-${WORKSPACE}/DEFT-RLVR}"
VENV="${WORKSPACE}/envs/autovla_overlay_py312"
VENV_SITE="${VENV}/lib/python3.12/site-packages"

source "${VENV}/bin/activate"
cd "${REPO_ROOT}"

export PYTHONPATH="${REPO_ROOT}:${REPO_ROOT}/third_party/verl:${VENV_SITE}:${PYTHONPATH:-}"
export TOKENIZERS_PARALLELISM=false
export TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD=true
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0,1,2,3,4,5,6,7,8,9,10,11,12,13,14,15}"
export RAY_EXPERIMENTAL_NOSET_CUDA_VISIBLE_DEVICES="${RAY_EXPERIMENTAL_NOSET_CUDA_VISIBLE_DEVICES:-1}"

python3 -c "import verl; print('verl:', verl.__file__)"

# 数据(因果 MCQ RL 5000)
TRAIN_FILE="${TRAIN_FILE:-${ARTIFACT_ROOT}/causal_mcq_rl_20260626/causal_mcq_rl_5000.jsonl}"
train_path="[\"${TRAIN_FILE}\"]"
# val 用独立 held-out(hard100 pass@1 曲线), 默认回退 train_file 占位
VAL_FILE="${VAL_FILE:-${TRAIN_FILE}}"
test_path="[\"${VAL_FILE}\"]"

# 起点模型: 冷启动 ep2 (S62) HF
MODEL_BASE="${MODEL_BASE:-${MODEL_ROOT}/qwen3-vl-8b-instruct}"

# 自定义 agent-loop 注册
AGENT_LOOP_CONFIG="${AGENT_LOOP_CONFIG:-${REPO_ROOT}/scripts/verl/agent_loop_config_blind_mcq.yaml}"

TIMESTAMP="$(date '+%Y%m%d_%H%M%S')"
PROJECT_NAME="CausalMCQ-RL-Qwen3VL-8B"
EXPR_NAME="${EXPR_NAME:-GRPO_CausalMCQ_twoturn_${TIMESTAMP}}"

RUN_DIR1=${PROJECT_ROOT}/verl_run
RUN_DIR2=${ARTIFACT_ROOT_PARENT}/verl_run
DEFAULT_LOCAL_DIR="${RUN_DIR2}/checkpoints/${PROJECT_NAME}/${EXPR_NAME}"
ROLLOUT_DATA_DIR="${RUN_DIR1}/log/${PROJECT_NAME}/${EXPR_NAME}/rollout"
VALIDATION_DATA_DIR="${RUN_DIR1}/log/${PROJECT_NAME}/${EXPR_NAME}/validation"
export TENSORBOARD_DIR="${RUN_DIR1}/tensorboard_log/${PROJECT_NAME}/${EXPR_NAME}"

# 生成参数: two-turn 需放大 response_length(容 turn1规划+注入选项+turn2);
# 实测冷启动长CoT学生单轮 mean6k/p90~11k, 总容器 24576 容两轮各<=12000+注入(见 memory coldstart-cot-rl-response-length)
max_prompt_length="${MAX_PROMPT_LENGTH:-12288}"
max_response_length="${MAX_RESPONSE_LENGTH:-24576}"
temperature=1.0
top_p=0.95
top_k=-1
# 训练内 val 采样方式与 rollout 完全一致(temp1.0/top_p0.95/top_k-1), 仅 n=1(pass@1 曲线)
val_top_p="${VAL_TOP_P:-0.95}"
val_temperature="${VAL_TEMPERATURE:-1.0}"
n="${ROLLOUT_N:-16}"
# val 采样数: 默认 1(pass@1 曲线, 与训练一致); 评测时可 env 覆盖(如 VAL_N=8 估每题命中概率/方差)
val_n="${VAL_N:-1}"

train_batch_size="${TRAIN_BATCH_SIZE:-16}"
val_batch_size="${VAL_BATCH_SIZE:-16}"
train_max_samples="${TRAIN_MAX_SAMPLES:-5000}"
val_max_samples="${VAL_MAX_SAMPLES:-16}"
train_mini_batch_size="${TRAIN_MINI_BATCH_SIZE:-16}"
loss_mode=vanilla
clip_ratio_low=0.2
clip_ratio_high=0.28
clip_ratio_c=3.0
entropy_coeff=0
grad_clip=1.0
loss_agg_mode=token-mean
use_kl_in_reward=False
kl_coef=0.04
use_kl_loss=True
kl_loss_coef=0.001
weight_decay=0.01
lr_scheduler_type=constant
lr_warmup_steps_ratio=0.0
lora_rank=0
lora_alpha=32

export VERL_AGENT_LOOP_MAX_CONCURRENT_PER_WORKER="${VERL_AGENT_LOOP_MAX_CONCURRENT_PER_WORKER:-1}"
export VERL_SKIP_BAD_VISION_SAMPLE="${VERL_SKIP_BAD_VISION_SAMPLE:-1}"
export VERL_VL_UNIFIED_VIDEO_CACHE_SIZE="${VERL_VL_UNIFIED_VIDEO_CACHE_SIZE:-64}"
export VERL_VL_UNIFIED_CACHE_TRIAL_ID="${EXPR_NAME}"
export VERL_VLLM_PORT_BASE="${VERL_VLLM_PORT_BASE:-20000}"
export VERL_VLLM_PORT_STRIDE="${VERL_VLLM_PORT_STRIDE:-16}"
# 不用 traj token
export TRAJ_TOKEN_MAP=""
export TRAJ_TOKEN_SIMILARITY=""
export VERL_REWARD_KEEP_SPECIAL_TOKENS="${VERL_REWARD_KEEP_SPECIAL_TOKENS:-1}"
# 每轮(turn-1规划/turn-2答案)生成上限, blind_mcq agent-loop 读取; 与 response_length(两轮总容器)解耦, 覆盖 p90~11k
export BLIND_MCQ_TURN_MAX_TOKENS="${BLIND_MCQ_TURN_MAX_TOKENS:-12000}"

# rubric judge(397B) 复合 reward: score = correct * rubric。judge 为外部 4 节点 vLLM 服务(forwarder 址)。
# 空 URL → reward 回退纯正确率(judge_fallback=1), 链路仍可跑(用于无 judge 的 smoke)。
export CAUSAL_MCQ_JUDGE_URLS="${CAUSAL_MCQ_JUDGE_URLS:-}"
export CAUSAL_MCQ_JUDGE_MODEL="${CAUSAL_MCQ_JUDGE_MODEL:-default}"
# judge HTTP 超时/重试/负载均衡(v5 设计: 大 timeout + HealthGatedPicker + instrumented judge):
# - picker(judge_client.HealthGatedPicker, 默认 health 模式): 后台抓 /metrics, 用 iteration_tokens
#   增量识别死锁 engine(running>0 且零进展), 新请求绕开死锁/重载节点。picker 救新请求, 救不了在飞请求。
# - timeout=600s: 正常最慢 ~120s(39k prefill ~50s + admission 队列 ~70s), 600s 是 5×余量→绝不断正常请求
#   (避免 mid-prefill 断连, 既防 §2.4 ghost-KV 死循环, 也顺带验证"断连是否死锁触发器"假设);
#   死锁时在飞请求 600s 砍断→picker 重路由到健康节点(死一次锁代价 ~10min, 可忍)。不是 1.2M(v4 教训:
#   在飞请求 hang 13.9 天 = 整步 hang)。
# - max_attempts=3: 有 picker, 重试必落健康节点, 1-2 次成; 3×600s=1800s 兜底(远好于 100×600s=16hr)。
export CAUSAL_MCQ_JUDGE_TIMEOUT="${CAUSAL_MCQ_JUDGE_TIMEOUT:-300}"
export CAUSAL_MCQ_JUDGE_MAX_ATTEMPTS="${CAUSAL_MCQ_JUDGE_MAX_ATTEMPTS:-6}"
export CAUSAL_MCQ_JUDGE_RETRY_INTERVAL="${CAUSAL_MCQ_JUDGE_RETRY_INTERVAL:-2}"
# 负载均衡: health=iteration 进展健康门+least-load(默认, 防死锁 engine); roundrobin=回退纯轮询(逃生口)
export CAUSAL_MCQ_JUDGE_LB_MODE="${CAUSAL_MCQ_JUDGE_LB_MODE:-health}"
export CAUSAL_MCQ_JUDGE_LB_REFRESH="${CAUSAL_MCQ_JUDGE_LB_REFRESH:-5}"
export CAUSAL_MCQ_JUDGE_LB_SCRAPE_TIMEOUT="${CAUSAL_MCQ_JUDGE_LB_SCRAPE_TIMEOUT:-2.5}"
# 四轴权重(顺序 GROUNDING/NO_HALLUCINATION/SPECIFICITY/COHERENCE), 空用默认 0.3/0.3/0.1/0.3
export CAUSAL_MCQ_RUBRIC_WEIGHTS="${CAUSAL_MCQ_RUBRIC_WEIGHTS:-}"
# rubric 模式 + text-only grader + perquestion/legacy max_tokens: 由 submit bootstrap export 进本 shell,
# 必须显式透传进 Ray runtime_env.env_vars(下文), 否则 reward worker 读模块默认 off, rubric 静默不生效
# (根因: 曾只注 JUDGE_URLS, 漏了 RUBRIC_MODE → v12/v13 resume 退化成纯 correct=base, 见 discussion_logs)。
export CAUSAL_MCQ_RUBRIC_MODE="${CAUSAL_MCQ_RUBRIC_MODE:-off}"
export CAUSAL_MCQ_GRADER_TEXT_ONLY="${CAUSAL_MCQ_GRADER_TEXT_ONLY:-0}"
export CAUSAL_MCQ_JUDGE_MAX_TOKENS="${CAUSAL_MCQ_JUDGE_MAX_TOKENS:-128}"
export CAUSAL_MCQ_JUDGE_MAX_TOKENS_PQ="${CAUSAL_MCQ_JUDGE_MAX_TOKENS_PQ:-256}"
# reward worker 数(judge HTTP 并发), 默认 16
export REWARD_NUM_WORKERS="${REWARD_NUM_WORKERS:-16}"

REWARD_PATH="${REWARD_PATH:-${REPO_ROOT}/tools/reward/causal_mcq_reward.py}"
REWARD_NAME="${REWARD_NAME:-compute_score}"
rollout_tp=1
train_sp=1
use_remove_padding="${USE_REMOVE_PADDING:-False}"
use_dynamic_bsz=False
micro_batch_size_per_gpu=1
max_token_len=$((max_prompt_length + max_response_length))
actor_ppo_max_token_len=$(( max_token_len / train_sp ))
infer_ppo_max_token_len=$(( max_token_len / train_sp ))
rollout_max_num_batched_tokens=${max_token_len}
# 长 CoT two-turn 拼接超 32768, 必须 >=65536(见 memory coldstart-cot-eval-maxlen-65536)
rollout_max_model_len="${ROLLOUT_MAX_MODEL_LEN:-65536}"
rollout_gpu_memory_utilization="${ROLLOUT_GPU_MEMORY_UTILIZATION:-0.65}"
offload=True
fsdp_model_dtype="${FSDP_MODEL_DTYPE:-bf16}"
nnodes="${NNODES:-1}"
num_gpus="${NUM_GPUS:-16}"
fsdp_size="${FSDP_SIZE:-${num_gpus}}"
agent_num_workers="${AGENT_NUM_WORKERS:-$(( nnodes * num_gpus / rollout_tp ))}"
save_freq="${SAVE_FREQ:-10}"
test_freq="${TEST_FREQ:--1}"
val_before_train="${VAL_BEFORE_TRAIN:-False}"
# val-only 评测模式(默认 False 不影响训练): True → 只跑一次 val 后退出(需配 VAL_BEFORE_TRAIN=True)
val_only="${VAL_ONLY:-False}"
total_epochs="${TOTAL_EPOCHS:-3}"
total_training_steps="${TOTAL_TRAINING_STEPS:-940}"

python3 -m verl.trainer.main_ppo \
    algorithm.adv_estimator=grpo \
    actor_rollout_ref.actor.policy_loss.loss_mode=${loss_mode} \
    algorithm.use_kl_in_reward=${use_kl_in_reward} \
    algorithm.kl_ctrl.kl_coef=${kl_coef} \
    data.train_files=${train_path} \
    data.val_files=${test_path} \
    data.train_max_samples=${train_max_samples} \
    data.val_max_samples=${val_max_samples} \
    data.train_batch_size=${train_batch_size} \
    data.val_batch_size=${val_batch_size} \
    data.max_prompt_length=${max_prompt_length} \
    data.max_response_length=${max_response_length} \
    data.filter_overlong_prompts=False \
    data.add_step_by_step_prompt=False \
    data.truncation='error' \
    data.image_key=images \
    data.video_key=videos \
    data.trust_remote_code=True \
    reward.custom_reward_function.path="${REWARD_PATH}" \
    reward.custom_reward_function.name=${REWARD_NAME} \
    reward.num_workers=${REWARD_NUM_WORKERS} \
    actor_rollout_ref.model.path=${MODEL_BASE} \
    actor_rollout_ref.actor.optim.lr=1e-6 \
    actor_rollout_ref.actor.optim.weight_decay=${weight_decay} \
    actor_rollout_ref.actor.optim.lr_scheduler_type=${lr_scheduler_type} \
    actor_rollout_ref.actor.optim.lr_warmup_steps_ratio=${lr_warmup_steps_ratio} \
    actor_rollout_ref.model.use_remove_padding=${use_remove_padding} \
    actor_rollout_ref.model.use_fused_kernels=False \
    actor_rollout_ref.model.enable_gradient_checkpointing=True \
    actor_rollout_ref.model.lora.rank=${lora_rank} \
    actor_rollout_ref.model.lora.alpha=${lora_alpha} \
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
    actor_rollout_ref.actor.fsdp_config.model_dtype=${fsdp_model_dtype} \
    actor_rollout_ref.rollout.tensor_model_parallel_size=${rollout_tp} \
    actor_rollout_ref.actor.ulysses_sequence_parallel_size=${train_sp} \
    actor_rollout_ref.ref.ulysses_sequence_parallel_size=${train_sp} \
    actor_rollout_ref.rollout.name=vllm \
    actor_rollout_ref.rollout.agent.num_workers=${agent_num_workers} \
    actor_rollout_ref.rollout.agent.agent_loop_config_path="${AGENT_LOOP_CONFIG}" \
    ${AGENT_LOOP_MANAGER_CLASS:++actor_rollout_ref.rollout.agent.agent_loop_manager_class=${AGENT_LOOP_MANAGER_CLASS}} \
    +actor_rollout_ref.rollout.engine_kwargs.vllm.mm_processor_cache_gb=0 \
    actor_rollout_ref.rollout.checkpoint_engine.update_weights_bucket_megabytes=6144 \
    actor_rollout_ref.rollout.gpu_memory_utilization=${rollout_gpu_memory_utilization} \
    actor_rollout_ref.rollout.enable_chunked_prefill=True \
    actor_rollout_ref.rollout.enforce_eager=False \
    actor_rollout_ref.rollout.free_cache_engine=True \
    actor_rollout_ref.rollout.max_model_len=${rollout_max_model_len} \
    actor_rollout_ref.rollout.log_prob_micro_batch_size_per_gpu=${micro_batch_size_per_gpu} \
    actor_rollout_ref.rollout.log_prob_use_dynamic_bsz=${use_dynamic_bsz} \
    actor_rollout_ref.rollout.log_prob_max_token_len_per_gpu=${infer_ppo_max_token_len} \
    actor_rollout_ref.rollout.max_num_batched_tokens=${rollout_max_num_batched_tokens} \
    actor_rollout_ref.rollout.temperature=${temperature} \
    actor_rollout_ref.rollout.top_p=${top_p} \
    actor_rollout_ref.rollout.top_k=${top_k} \
    actor_rollout_ref.rollout.val_kwargs.temperature=${val_temperature} \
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
    actor_rollout_ref.ref.fsdp_config.model_dtype=${fsdp_model_dtype} \
    trainer.critic_warmup=0 \
    trainer.logger='["console","tensorboard"]' \
    trainer.project_name=${PROJECT_NAME} \
    trainer.experiment_name=${EXPR_NAME} \
    trainer.default_local_dir=${DEFAULT_LOCAL_DIR} \
    trainer.rollout_data_dir=${ROLLOUT_DATA_DIR} \
    trainer.validation_data_dir=${VALIDATION_DATA_DIR} \
    +ray_kwargs.ray_init.runtime_env.env_vars.TENSORBOARD_DIR=${TENSORBOARD_DIR} \
    +ray_kwargs.ray_init.runtime_env.env_vars.PYTHONPATH="${PYTHONPATH}" \
    +ray_kwargs.ray_init.runtime_env.env_vars.LD_LIBRARY_PATH="${LD_LIBRARY_PATH}" \
    +ray_kwargs.ray_init.runtime_env.env_vars.CUDA_VISIBLE_DEVICES="\"${CUDA_VISIBLE_DEVICES}\"" \
    +ray_kwargs.ray_init.runtime_env.env_vars.RAY_EXPERIMENTAL_NOSET_CUDA_VISIBLE_DEVICES="\"${RAY_EXPERIMENTAL_NOSET_CUDA_VISIBLE_DEVICES}\"" \
    +ray_kwargs.ray_init.runtime_env.env_vars.VERL_AGENT_LOOP_MAX_CONCURRENT_PER_WORKER="\"${VERL_AGENT_LOOP_MAX_CONCURRENT_PER_WORKER}\"" \
    +ray_kwargs.ray_init.runtime_env.env_vars.VERL_SKIP_BAD_VISION_SAMPLE="\"${VERL_SKIP_BAD_VISION_SAMPLE}\"" \
    +ray_kwargs.ray_init.runtime_env.env_vars.VERL_VL_UNIFIED_VIDEO_CACHE_SIZE="\"${VERL_VL_UNIFIED_VIDEO_CACHE_SIZE}\"" \
    +ray_kwargs.ray_init.runtime_env.env_vars.VERL_VL_UNIFIED_CACHE_TRIAL_ID="\"${VERL_VL_UNIFIED_CACHE_TRIAL_ID}\"" \
    +ray_kwargs.ray_init.runtime_env.env_vars.VERL_VLLM_PORT_BASE="\"${VERL_VLLM_PORT_BASE}\"" \
    +ray_kwargs.ray_init.runtime_env.env_vars.VERL_VLLM_PORT_STRIDE="\"${VERL_VLLM_PORT_STRIDE}\"" \
    +ray_kwargs.ray_init.runtime_env.env_vars.TRAJ_TOKEN_MAP="\"${TRAJ_TOKEN_MAP}\"" \
    +ray_kwargs.ray_init.runtime_env.env_vars.TRAJ_TOKEN_SIMILARITY="\"${TRAJ_TOKEN_SIMILARITY}\"" \
    +ray_kwargs.ray_init.runtime_env.env_vars.VERL_REWARD_KEEP_SPECIAL_TOKENS="\"${VERL_REWARD_KEEP_SPECIAL_TOKENS}\"" \
    +ray_kwargs.ray_init.runtime_env.env_vars.BLIND_MCQ_TURN_MAX_TOKENS="\"${BLIND_MCQ_TURN_MAX_TOKENS}\"" \
    +ray_kwargs.ray_init.runtime_env.env_vars.CAUSAL_MCQ_JUDGE_URLS="\"${CAUSAL_MCQ_JUDGE_URLS}\"" \
    +ray_kwargs.ray_init.runtime_env.env_vars.CAUSAL_MCQ_JUDGE_MODEL="\"${CAUSAL_MCQ_JUDGE_MODEL}\"" \
    +ray_kwargs.ray_init.runtime_env.env_vars.CAUSAL_MCQ_RUBRIC_WEIGHTS="\"${CAUSAL_MCQ_RUBRIC_WEIGHTS}\"" \
    +ray_kwargs.ray_init.runtime_env.env_vars.CAUSAL_MCQ_RUBRIC_MODE="\"${CAUSAL_MCQ_RUBRIC_MODE}\"" \
    +ray_kwargs.ray_init.runtime_env.env_vars.CAUSAL_MCQ_GRADER_TEXT_ONLY="\"${CAUSAL_MCQ_GRADER_TEXT_ONLY}\"" \
    +ray_kwargs.ray_init.runtime_env.env_vars.CAUSAL_MCQ_JUDGE_MAX_TOKENS="\"${CAUSAL_MCQ_JUDGE_MAX_TOKENS}\"" \
    +ray_kwargs.ray_init.runtime_env.env_vars.CAUSAL_MCQ_JUDGE_MAX_TOKENS_PQ="\"${CAUSAL_MCQ_JUDGE_MAX_TOKENS_PQ}\"" \
    +ray_kwargs.ray_init.runtime_env.env_vars.CAUSAL_MCQ_JUDGE_TIMEOUT="\"${CAUSAL_MCQ_JUDGE_TIMEOUT}\"" \
    +ray_kwargs.ray_init.runtime_env.env_vars.CAUSAL_MCQ_JUDGE_MAX_ATTEMPTS="\"${CAUSAL_MCQ_JUDGE_MAX_ATTEMPTS}\"" \
    +ray_kwargs.ray_init.runtime_env.env_vars.CAUSAL_MCQ_JUDGE_RETRY_INTERVAL="\"${CAUSAL_MCQ_JUDGE_RETRY_INTERVAL}\"" \
    +ray_kwargs.ray_init.runtime_env.env_vars.CAUSAL_MCQ_JUDGE_LB_MODE="\"${CAUSAL_MCQ_JUDGE_LB_MODE}\"" \
    +ray_kwargs.ray_init.runtime_env.env_vars.CAUSAL_MCQ_JUDGE_LB_REFRESH="\"${CAUSAL_MCQ_JUDGE_LB_REFRESH}\"" \
    +ray_kwargs.ray_init.runtime_env.env_vars.CAUSAL_MCQ_JUDGE_LB_SCRAPE_TIMEOUT="\"${CAUSAL_MCQ_JUDGE_LB_SCRAPE_TIMEOUT}\"" \
    trainer.n_gpus_per_node=${num_gpus} \
    trainer.nnodes=${nnodes} \
    trainer.save_freq=${save_freq} \
    trainer.test_freq=${test_freq} \
    trainer.val_before_train=${val_before_train} \
    trainer.val_only=${val_only} \
    trainer.total_epochs=${total_epochs} \
    trainer.total_training_steps=${total_training_steps}
