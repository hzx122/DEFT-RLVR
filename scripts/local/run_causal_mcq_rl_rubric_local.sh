#!/usr/bin/env bash
# 本地单机(1 node / 16 卡)因果 MCQ two-turn 盲选 GRPO RL —— 正式运行(rubric 版, 全 v12/v13 参数)。
#
# rubric 模式: CAUSAL_MCQ_RUBRIC_MODE=legacy4axis + JUDGE_URLS 指向外部 rubric judge vLLM
#   + GRADER_TEXT_ONLY=1(去图只发文本, 噪声 -71%, 见 memory rubric-grader-text-only-removes-noise)。
#   reward = mcq_correct * rubric(乘法式复合), judge 失败/超时/无帧 → 非惩罚性回退纯 mcq_correct。
#   起点 = Qwen3-VL-8B-Instruct(v12/v13 同款 InstructBase)。
#
# 必须先起 rubric judge(另一终端或同机后台), 再跑本脚本:
#   source scripts/env/activate_autovla_py312.sh   # 需 PROJECT_ROOT/ENVS_ROOT/AUTOVLA_* 占位符
#   MODEL_ROOT=<模型根> bash scripts/local/serve_judge_local.sh   # 397B Int4, port 8920
# JUDGE_URLS 默认指向该本地 judge; 换端口/换 judge 模型(如 35B-A3B)改 CAUSAL_MCQ_JUDGE_URLS 即可。
#
# 与 norubric 脚本 run_causal_mcq_rl_norubric_local.sh 的唯一差异: RUBRIC_MODE/JUDGE_URLS/
#   GRADER_TEXT_ONLY 三项 + EXPR_NAME 命名。其余逐字一致(mp4 过滤 / 长 CoT 三件套 / 2000 步 /
#   5000+hard100 全量 / NodeLocal manager)。
#
# 无绝对路径: 所有路径走占位符(PROJECT_ROOT/ARTIFACT_ROOT/MODEL_ROOT 用户设; REPO 自定位;
#   MCQ_RL_DATA_ROOT 默认指向 repo 同级的 DEFT-RLVR-data/data, 可覆盖)。
#
# 已知风险(见 memory local-ray-init-connect-hang-shared-node): 本共享节点 ray driver
#   ray.init() 有概率卡 CoreWorker→GCS connect。若卡住非本脚本 bug, 属节点环境问题。
#   另见 memory rubric-reward-worse-than-norubric: rubric reward 实测不如纯 correct, 本入口
#   主要供 baseline 对比与复现 v12/v13。
#
# 用法:
#   export PROJECT_ROOT=<含 envs/ 的 workspace> ARTIFACT_ROOT=<可写输出根> MODEL_ROOT=<模型根>
#   # 另开终端: MODEL_ROOT=... bash scripts/local/serve_judge_local.sh   # 起 judge
#   bash scripts/local/run_causal_mcq_rl_rubric_local.sh
# 所有变量均可命令行覆盖(见下)。先解包 DEFT-RLVR-data.zip 到 ${REPO}/../DEFT-RLVR-data 再跑。
set -xeuo pipefail

# ---- 自定位 repo(不依赖仓库名, 不写绝对路径) ----
REPO="${AUTOVLA_REPO:-$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)}"
export AUTOVLA_REPO="${REPO}"
WORKSPACE="${PROJECT_ROOT:?set PROJECT_ROOT to the workspace dir that contains envs/}"
export ENVS_ROOT="${ENVS_ROOT:-${WORKSPACE}/envs}"
export ARTIFACT_ROOT="${ARTIFACT_ROOT:?set ARTIFACT_ROOT (writable output root)}"
export ARTIFACT_ROOT_PARENT="${ARTIFACT_ROOT_PARENT:-${ARTIFACT_ROOT}}"   # grpo entry 需要(checkpoint 根)
export MODEL_ROOT="${MODEL_ROOT:?set MODEL_ROOT (pretrained model root)}"

# ---- 数据: 5000/hard100 自动滤成 mp4-only(滤掉内部 H265 descriptor 样本, 否则 verl 走 turbo_data 崩) ----
MCQ_RL_DATA_ROOT="${MCQ_RL_DATA_ROOT:-${REPO}/../DEFT-RLVR-data/data}"
TRAIN_SRC="${MCQ_RL_DATA_ROOT}/causal_mcq_rl_5000_frames_rubrics.jsonl"
VAL_SRC="${MCQ_RL_DATA_ROOT}/causal_mcq_hard100_val_frames_rubrics.jsonl"
test -s "${TRAIN_SRC}"   # 先解包 DEFT-RLVR-data.zip 到 ${REPO}/../DEFT-RLVR-data
test -s "${VAL_SRC}" || VAL_SRC="${TRAIN_SRC}"   # 无独立 val 时回退 train
TRAIN_MP4="${ARTIFACT_ROOT}/causal_mcq_rl_5000_mp4only.jsonl"
VAL_MP4="${ARTIFACT_ROOT}/causal_mcq_hard100_val_mp4only.jsonl"
mkdir -p "${ARTIFACT_ROOT}"
if [ "${TRAIN_MP4}" = "${VAL_MP4}" ]; then :; fi
if [ ! -s "${TRAIN_MP4}" ] || [ "${TRAIN_SRC}" -nt "${TRAIN_MP4}" ]; then
  python3 "${REPO}/tools/data_pipeline/filter_mp4_only_rl_data.py" --input "${TRAIN_SRC}" --output "${TRAIN_MP4}"
fi
if [ "${VAL_SRC}" != "${TRAIN_SRC}" ]; then
  if [ ! -s "${VAL_MP4}" ] || [ "${VAL_SRC}" -nt "${VAL_MP4}" ]; then
    python3 "${REPO}/tools/data_pipeline/filter_mp4_only_rl_data.py" --input "${VAL_SRC}" --output "${VAL_MP4}"
  fi
  export TRAIN_FILE="${TRAIN_FILE:-${TRAIN_MP4}}"
  export VAL_FILE="${VAL_FILE:-${VAL_MP4}}"
else
  export TRAIN_FILE="${TRAIN_FILE:-${TRAIN_MP4}}"
  export VAL_FILE="${VAL_FILE:-${VAL_MP4}}"
fi
export MODEL_BASE="${MODEL_BASE:-${MODEL_ROOT}/Qwen3-VL-8B-Instruct}"

# ---- rubric: 复合 reward = mcq_correct * rubric, 调外部 judge ----
# RUBRIC_MODE=legacy4axis: 四轴 judge(GROUNDING/NO_HALLUCINATION/SPECIFICITY/COHERENCE);
#   换 perquestion 需数据带 extra_info.rubric_criteria(由 annotate_rubrics_for_rl_data.py 注入)。
# GRADER_TEXT_ONLY=1: judge 只收文本不发图(图片即噪声源, 见 memory rubric-grader-text-only-removes-noise)。
# JUDGE_URLS 默认指本地 397B Int4 judge(port 8920); 换 35B-A3B(port 8950)改本 env 即可。
export CAUSAL_MCQ_RUBRIC_MODE="${CAUSAL_MCQ_RUBRIC_MODE:-legacy4axis}"
export CAUSAL_MCQ_JUDGE_URLS="${CAUSAL_MCQ_JUDGE_URLS:-http://127.0.0.1:8920}"
export CAUSAL_MCQ_JUDGE_MODEL="${CAUSAL_MCQ_JUDGE_MODEL:-default}"
export CAUSAL_MCQ_GRADER_TEXT_ONLY="${CAUSAL_MCQ_GRADER_TEXT_ONLY:-1}"
export REWARD_PATH="${REWARD_PATH:-${REPO}/tools/reward/causal_mcq_reward.py}"
export REWARD_NAME="${REWARD_NAME:-compute_score}"

# ---- 单机拓扑 ----
export NNODES=1
export NUM_GPUS="${NUM_GPUS:-16}"

# ---- 生成 / 长度(与 v12/v13 一致的 two-turn 长 CoT 三件套) ----
export ROLLOUT_N="${ROLLOUT_N:-16}"
export MAX_RESPONSE_LENGTH="${MAX_RESPONSE_LENGTH:-24576}"
export ROLLOUT_MAX_MODEL_LEN="${ROLLOUT_MAX_MODEL_LEN:-65536}"
export BLIND_MCQ_TURN_MAX_TOKENS="${BLIND_MCQ_TURN_MAX_TOKENS:-12000}"
export ROLLOUT_GPU_MEMORY_UTILIZATION="${ROLLOUT_GPU_MEMORY_UTILIZATION:-0.9}"
export VERL_AGENT_LOOP_MAX_CONCURRENT_PER_WORKER="${VERL_AGENT_LOOP_MAX_CONCURRENT_PER_WORKER:-16}"

# ---- batch / 训练步(正式: 2000 步, 每 30 步存 ckpt + val) ----
export TRAIN_BATCH_SIZE="${TRAIN_BATCH_SIZE:-16}"
export TRAIN_MINI_BATCH_SIZE="${TRAIN_MINI_BATCH_SIZE:-16}"
export VAL_BATCH_SIZE="${VAL_BATCH_SIZE:-16}"
export TOTAL_TRAINING_STEPS="${TOTAL_TRAINING_STEPS:-2000}"
export TOTAL_EPOCHS="${TOTAL_EPOCHS:-1}"
export SAVE_FREQ="${SAVE_FREQ:-30}"
export TEST_FREQ="${TEST_FREQ:-30}"
export VAL_MAX_SAMPLES="${VAL_MAX_SAMPLES:-100}"

# ---- 不用 traj token(与 v12/v13 一致) ----
export TRAJ_TOKEN_MAP=""
export TRAJ_TOKEN_SIMILARITY=""
export VERL_REWARD_KEEP_SPECIAL_TOKENS=1

export AGENT_LOOP_MANAGER_CLASS="${AGENT_LOOP_MANAGER_CLASS:-tools.verl_agent_loops.node_local_routing.NodeLocalAgentLoopManager}"
export EXPR_NAME="${EXPR_NAME:-CausalMCQ_RL_rubric_local_1Node_n${ROLLOUT_N}_resp${MAX_RESPONSE_LENGTH}_InstructBase}"

test -s "${TRAIN_FILE}"
test -s "${VAL_FILE}"

cd "${REPO}"
echo "[formal] EXPR=${EXPR_NAME} rubric=${CAUSAL_MCQ_RUBRIC_MODE} judge=${CAUSAL_MCQ_JUDGE_URLS} text_only=${CAUSAL_MCQ_GRADER_TEXT_ONLY} nnodes=1 gpus=${NUM_GPUS} steps=${TOTAL_TRAINING_STEPS} train=${TRAIN_FILE}"
ray stop --force >/dev/null 2>&1 || true    # 清残留本地 ray, 避免连 stale 集群

bash scripts/verl/grpo_causal_mcq_twoturn.sh
