#!/usr/bin/env bash
# 4 节点(4 node × 16 卡)因果 MCQ two-turn 盲选 GRPO RL —— 通用多机多卡启动(rubric/norubric 可切)。
#
# 与单机版 run_causal_mcq_rl_{norubric,rubric}_local.sh 的差异:
#   - NNODES=4, 不在本机起 ray, 而是连外部 ray cluster(由 start_ray_head.sh + start_ray_worker.sh 组好);
#     通过 export RAY_ADDRESS 让 verl main_ppo 的 ray.init() 连集群(grpo 入口不设 ray_init.address,
#     默认读 RAY_ADDRESS 环境变量, 已核实)。
#   - 不跑 ray stop --force(会杀外部集群), 改 ray status 自检集群就绪。
#   - rubric/norubric 由 RUBRIC env 切: RUBRIC=1 开 rubric(需另起 judge), 默认 0=norubric。
#   - 其余逐字沿用单机版(mp4 过滤 / 长 CoT 三件套 / 5000+hard100 / NodeLocal manager)。
#
# 多节点数据可见性: ARTIFACT_ROOT 与 MCQ_RL_DATA_ROOT 必须是所有节点共享路径(共享 FS);
#   mp4 过滤产物落 ARTIFACT_ROOT, worker 也经此读 TRAIN_FILE + video file:// 路径。
#
# 4 节点 rubric 的 judge: 本入口不在集群内起 judge(judge 占资源)。另在独立节点/单机起:
#   MODEL_ROOT=<模型根> bash scripts/local/serve_judge_local.sh   # 397B Int4, port 8920
# 再把 CAUSAL_MCQ_JUDGE_URLS 指向该 judge 的 <judge 节点 IP>:8920 即可。
#
# 用法(在 head 节点跑; 前置: 4 节点已 start_ray_head.sh / start_ray_worker.sh 组好 cluster):
#   export PROJECT_ROOT=<含 envs/ 的 workspace> ARTIFACT_ROOT=<共享可写输出根> MODEL_ROOT=<模型根>
#   RAY_HEAD_HOST=<head IP> bash scripts/multi_node/run_causal_mcq_rl_4node.sh
#   # rubric 版: RAY_HEAD_HOST=<head> CAUSAL_MCQ_JUDGE_URLS=http://<judge IP>:8920 RUBRIC=1 bash ...4node.sh
set -xeuo pipefail

# ---- 自定位 repo ----
REPO="${AUTOVLA_REPO:-$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)}"
export AUTOVLA_REPO="${REPO}"
WORKSPACE="${PROJECT_ROOT:?set PROJECT_ROOT to the workspace dir that contains envs/}"
export ENVS_ROOT="${ENVS_ROOT:-${WORKSPACE}/envs}"
export ARTIFACT_ROOT="${ARTIFACT_ROOT:?set ARTIFACT_ROOT (shared writable output root)}"
export ARTIFACT_ROOT_PARENT="${ARTIFACT_ROOT_PARENT:-${ARTIFACT_ROOT}}"
export MODEL_ROOT="${MODEL_ROOT:?set MODEL_ROOT (pretrained model root)}"

# ---- 连外部 ray cluster ----
RAY_HEAD_HOST="${RAY_HEAD_HOST:?set RAY_HEAD_HOST (head node IP)}"
RAY_PORT="${RAY_PORT:-6379}"
export RAY_ADDRESS="ray://${RAY_HEAD_HOST}:${RAY_PORT}"
RAY_BIN="${ENVS_ROOT}/autovla_overlay_py312/bin/ray"
[ -x "${RAY_BIN}" ] || { echo "ray CLI not found: ${RAY_BIN}" >&2; exit 1; }
echo "[4node] ray cluster status:"
"${RAY_BIN}" status || { echo "ray cluster not ready; run start_ray_head.sh + start_ray_worker.sh first" >&2; exit 1; }

# ---- 数据: 5000/hard100 mp4-only(共享 FS) ----
MCQ_RL_DATA_ROOT="${MCQ_RL_DATA_ROOT:-${REPO}/../DEFT-RLVR-data/data}"
TRAIN_SRC="${MCQ_RL_DATA_ROOT}/causal_mcq_rl_5000_frames_rubrics.jsonl"
VAL_SRC="${MCQ_RL_DATA_ROOT}/causal_mcq_hard100_val_frames_rubrics.jsonl"
test -s "${TRAIN_SRC}"
test -s "${VAL_SRC}" || VAL_SRC="${TRAIN_SRC}"
TRAIN_MP4="${ARTIFACT_ROOT}/causal_mcq_rl_5000_mp4only.jsonl"
VAL_MP4="${ARTIFACT_ROOT}/causal_mcq_hard100_val_mp4only.jsonl"
mkdir -p "${ARTIFACT_ROOT}"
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

# ---- rubric / norubric 由 RUBRIC env 切 ----
RUBRIC="${RUBRIC:-0}"
if [ "${RUBRIC}" = "1" ]; then
  export CAUSAL_MCQ_RUBRIC_MODE="${CAUSAL_MCQ_RUBRIC_MODE:-legacy4axis}"
  export CAUSAL_MCQ_JUDGE_URLS="${CAUSAL_MCQ_JUDGE_URLS:?rubric on -> set CAUSAL_MCQ_JUDGE_URLS (judge node http://IP:port)}"
  export CAUSAL_MCQ_JUDGE_MODEL="${CAUSAL_MCQ_JUDGE_MODEL:-default}"
  export CAUSAL_MCQ_GRADER_TEXT_ONLY="${CAUSAL_MCQ_GRADER_TEXT_ONLY:-1}"
  EXPR_TAG="rubric"
else
  export CAUSAL_MCQ_RUBRIC_MODE="off"
  export CAUSAL_MCQ_JUDGE_URLS=""
  unset CAUSAL_MCQ_GRADER_TEXT_ONLY || true
  EXPR_TAG="norubric"
fi
export REWARD_PATH="${REWARD_PATH:-${REPO}/tools/reward/causal_mcq_reward.py}"
export REWARD_NAME="${REWARD_NAME:-compute_score}"

# ---- 多节点拓扑(4 节点 × 16 卡) ----
export NNODES="${NNODES:-4}"
export NUM_GPUS="${NUM_GPUS:-16}"

# ---- 生成 / 长度(two-turn 长 CoT 三件套, 与单机一致) ----
export ROLLOUT_N="${ROLLOUT_N:-16}"
export MAX_RESPONSE_LENGTH="${MAX_RESPONSE_LENGTH:-24576}"
export ROLLOUT_MAX_MODEL_LEN="${ROLLOUT_MAX_MODEL_LEN:-65536}"
export BLIND_MCQ_TURN_MAX_TOKENS="${BLIND_MCQ_TURN_MAX_TOKENS:-12000}"
export ROLLOUT_GPU_MEMORY_UTILIZATION="${ROLLOUT_GPU_MEMORY_UTILIZATION:-0.9}"
export VERL_AGENT_LOOP_MAX_CONCURRENT_PER_WORKER="${VERL_AGENT_LOOP_MAX_CONCURRENT_PER_WORKER:-16}"

# ---- batch / 训练步 ----
export TRAIN_BATCH_SIZE="${TRAIN_BATCH_SIZE:-16}"
export TRAIN_MINI_BATCH_SIZE="${TRAIN_MINI_BATCH_SIZE:-16}"
export VAL_BATCH_SIZE="${VAL_BATCH_SIZE:-16}"
export TOTAL_TRAINING_STEPS="${TOTAL_TRAINING_STEPS:-2000}"
export TOTAL_EPOCHS="${TOTAL_EPOCHS:-1}"
export SAVE_FREQ="${SAVE_FREQ:-30}"
export TEST_FREQ="${TEST_FREQ:-30}"
export VAL_MAX_SAMPLES="${VAL_MAX_SAMPLES:-100}"

# ---- 不用 traj token ----
export TRAJ_TOKEN_MAP=""
export TRAJ_TOKEN_SIMILARITY=""
export VERL_REWARD_KEEP_SPECIAL_TOKENS=1

# NodeLocal manager: rollout worker 只路由本节点 vLLM server, 避免跨节点传 video tensor
export AGENT_LOOP_MANAGER_CLASS="${AGENT_LOOP_MANAGER_CLASS:-tools.verl_agent_loops.node_local_routing.NodeLocalAgentLoopManager}"
export EXPR_NAME="${EXPR_NAME:-CausalMCQ_RL_${EXPR_TAG}_4Node_n${ROLLOUT_N}_resp${MAX_RESPONSE_LENGTH}_InstructBase}"

test -s "${TRAIN_FILE}"
test -s "${VAL_FILE}"

cd "${REPO}"
echo "[4node] EXPR=${EXPR_NAME} rubric=${CAUSAL_MCQ_RUBRIC_MODE} judge=${CAUSAL_MCQ_JUDGE_URLS:-<none>} nnodes=${NNODES} gpus/node=${NUM_GPUS} steps=${TOTAL_TRAINING_STEPS} train=${TRAIN_FILE} RAY_ADDRESS=${RAY_ADDRESS}"
# 注意: 不跑 ray stop --force(会杀外部集群)。集群已由上面 ray status 验证。

bash scripts/verl/grpo_causal_mcq_twoturn.sh
