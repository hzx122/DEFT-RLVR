#!/usr/bin/env bash
# 本地单机(1 node / 16 卡)因果 MCQ two-turn 盲选 GRPO RL —— SMOKE(快速冒烟, 2 步)。
# no-rubric 模式: CAUSAL_MCQ_RUBRIC_MODE=off + 空 JUDGE_URLS → reward=纯 MCQ-correct,
#   不调外部 judge, 链路自洽可离线跑。验证开源代码仓 + 开源数据 + 当前镜像 env 能跑通 RL。
# 起 397B teacher 不需要(no-rubric reward 只看 FINAL_CHOICE==oracle, 纯规则)。
#
# 与正式脚本 run_causal_mcq_rl_norubric_local.sh 的区别: 小 ROLLOUT_N / 短生成长度 / 2 步,
#   用 smoke20(20 条) 数据, ~3-5min 跑完(含 8B FSDP + 16 vllm rollout 加载)。
#
# 无绝对路径: 所有路径走占位符(PROJECT_ROOT/ARTIFACT_ROOT/MODEL_ROOT 用户设; REPO 自定位;
#   MCQ_RL_DATA_ROOT 默认指向 repo 同级的 DEFT-RLVR-data/data, 可覆盖)。
#
# 用法:
#   export PROJECT_ROOT=<含 envs/ 的 workspace> ARTIFACT_ROOT=<可写输出根> MODEL_ROOT=<模型根>
#   bash scripts/local/run_causal_mcq_rl_smoke_local.sh
# 所有变量均可命令行覆盖(见下)。
set -xeuo pipefail

# ---- 自定位 repo(不依赖仓库名, 不写绝对路径) ----
REPO="${AUTOVLA_REPO:-$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)}"
export AUTOVLA_REPO="${REPO}"
WORKSPACE="${PROJECT_ROOT:?set PROJECT_ROOT to the workspace dir that contains envs/}"
export ENVS_ROOT="${ENVS_ROOT:-${WORKSPACE}/envs}"
export ARTIFACT_ROOT="${ARTIFACT_ROOT:?set ARTIFACT_ROOT (writable output root)}"
export ARTIFACT_ROOT_PARENT="${ARTIFACT_ROOT_PARENT:-${ARTIFACT_ROOT}}"   # grpo entry 需要(checkpoint 根)
export MODEL_ROOT="${MODEL_ROOT:?set MODEL_ROOT (pretrained model root)}"

# ---- 数据: smoke20 自动滤成 mp4-only(滤掉内部 H265 descriptor 样本, 否则 verl 走 turbo_data 崩) ----
MCQ_RL_DATA_ROOT="${MCQ_RL_DATA_ROOT:-${REPO}/../DEFT-RLVR-data/data}"
SMOKE_SRC="${MCQ_RL_DATA_ROOT}/causal_mcq_rl_smoke20_frames_rubrics.jsonl"
SMOKE_MP4="${ARTIFACT_ROOT}/causal_mcq_rl_smoke20_mp4only.jsonl"
test -s "${SMOKE_SRC}"
if [ ! -s "${SMOKE_MP4}" ] || [ "${SMOKE_SRC}" -nt "${SMOKE_MP4}" ]; then
  mkdir -p "$(dirname "${SMOKE_MP4}")"
  python3 "${REPO}/tools/data_pipeline/filter_mp4_only_rl_data.py" --input "${SMOKE_SRC}" --output "${SMOKE_MP4}"
fi
export TRAIN_FILE="${TRAIN_FILE:-${SMOKE_MP4}}"
export VAL_FILE="${VAL_FILE:-${SMOKE_MP4}}"          # smoke 无独立 val, 用 train 占位(test_freq=-1)
export MODEL_BASE="${MODEL_BASE:-${MODEL_ROOT}/Qwen3-VL-8B-Instruct}"

# ---- no rubric: 纯正确率 reward, 不调 judge ----
export CAUSAL_MCQ_RUBRIC_MODE="off"
export CAUSAL_MCQ_JUDGE_URLS=""
unset CAUSAL_MCQ_GRADER_TEXT_ONLY || true
export REWARD_PATH="${REWARD_PATH:-${REPO}/tools/reward/causal_mcq_reward.py}"
export REWARD_NAME="${REWARD_NAME:-compute_score}"

# ---- 单机拓扑 ----
export NNODES=1
export NUM_GPUS="${NUM_GPUS:-16}"

# ---- 生成 / 长度(smoke 缩小, 提速; 完整参数见 run_causal_mcq_rl_norubric_local.sh) ----
export ROLLOUT_N="${ROLLOUT_N:-4}"
export MAX_RESPONSE_LENGTH="${MAX_RESPONSE_LENGTH:-4096}"
export ROLLOUT_MAX_MODEL_LEN="${ROLLOUT_MAX_MODEL_LEN:-8192}"
export BLIND_MCQ_TURN_MAX_TOKENS="${BLIND_MCQ_TURN_MAX_TOKENS:-2048}"
export ROLLOUT_GPU_MEMORY_UTILIZATION="${ROLLOUT_GPU_MEMORY_UTILIZATION:-0.5}"
export VERL_AGENT_LOOP_MAX_CONCURRENT_PER_WORKER="${VERL_AGENT_LOOP_MAX_CONCURRENT_PER_WORKER:-4}"

# ---- batch / 训练步(smoke: 2 步) ----
export TRAIN_BATCH_SIZE="${TRAIN_BATCH_SIZE:-4}"
export TRAIN_MINI_BATCH_SIZE="${TRAIN_MINI_BATCH_SIZE:-4}"
export VAL_BATCH_SIZE="${VAL_BATCH_SIZE:-4}"
export TOTAL_TRAINING_STEPS="${TOTAL_TRAINING_STEPS:-2}"
export TOTAL_EPOCHS="${TOTAL_EPOCHS:-1}"
export SAVE_FREQ="${SAVE_FREQ:-2}"
export TEST_FREQ="${TEST_FREQ:--1}"          # smoke 不跑训练内 val
export VAL_MAX_SAMPLES="${VAL_MAX_SAMPLES:-4}"

# ---- 不用 traj token(与 v12/v13 一致) ----
export TRAJ_TOKEN_MAP=""
export TRAJ_TOKEN_SIMILARITY=""
export VERL_REWARD_KEEP_SPECIAL_TOKENS=1

export AGENT_LOOP_MANAGER_CLASS="${AGENT_LOOP_MANAGER_CLASS:-tools.verl_agent_loops.node_local_routing.NodeLocalAgentLoopManager}"
export EXPR_NAME="${EXPR_NAME:-CausalMCQ_RL_smoke_1Node_n${ROLLOUT_N}_resp${MAX_RESPONSE_LENGTH}_InstructBase}"

test -s "${TRAIN_FILE}"
test -s "${VAL_FILE}"

cd "${REPO}"
echo "[smoke] EXPR=${EXPR_NAME} rubric=off judge=<none> nnodes=1 gpus=${NUM_GPUS} steps=${TOTAL_TRAINING_STEPS} train=${TRAIN_FILE}"
ray stop --force >/dev/null 2>&1 || true    # 清残留本地 ray, 避免连 stale 集群

bash scripts/verl/grpo_causal_mcq_twoturn.sh
