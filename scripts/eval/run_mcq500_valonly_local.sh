#!/usr/bin/env bash
# mcq500 val-only dump(本地单节点 16 卡, standalone)—— per ckpt 跑两轮盲选 val, 产 dump 供开放评测。
#
# 复用 参考流程 的 val-only 调用口径, 去 DLC/内部 ckpt 路径,
# 改 CKPTS_OVERRIDE 用户自备 + autovla_overlay env。口径: blind_mcq_agent 两轮盲选、video 输入、
# temp1.0/top_p0.95、VAL_N=8(可覆盖)、FINAL_CHOICE==oracle。dump 落
# ${PROJECT_ROOT}/verl_run/log/CausalMCQ-RL-Qwen3VL-8B/MCQ500Val_<name>/validation/0.jsonl(500×8=4000 行)。
# 下游 open-eval(eval_mcq500_turn1_hld_quality.py)直接读 raw dump。
#
# 无绝对路径: PROJECT_ROOT/ARTIFACT_ROOT/MODEL_ROOT 占位; REPO 自定位; VAL_FILE 默认 repo 同级
# DEFT-RLVR-data/data(需先解包 DEFT-RLVR-data.zip)。CKPTS_OVERRIDE="name1=/hf/path1 name2=/hf/path2"(空格分隔)。
#
# 用法:
#   export PROJECT_ROOT=<含 envs/> ARTIFACT_ROOT=<可写输出根> MODEL_ROOT=<模型根>
#   export CKPTS_OVERRIDE="base8b=${MODEL_ROOT}/Qwen3-VL-8B-Instruct"
#   bash scripts/eval/run_mcq500_valonly_local.sh           # VAL_N=8 全量 500 题
#   VAL_N=2 MAX_QUESTIONS=5 bash scripts/eval/run_mcq500_valonly_local.sh  # smoke
set -uo pipefail

REPO="${AUTOVLA_REPO:-$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)}"
export AUTOVLA_REPO="${REPO}"
WORKSPACE="${PROJECT_ROOT:?set PROJECT_ROOT (workspace containing envs/)}"
export ENVS_ROOT="${ENVS_ROOT:-${WORKSPACE}/envs}"
export ARTIFACT_ROOT="${ARTIFACT_ROOT:?set ARTIFACT_ROOT (writable output root)}"
export ARTIFACT_ROOT_PARENT="${ARTIFACT_ROOT_PARENT:-${ARTIFACT_ROOT}}"
export MODEL_ROOT="${MODEL_ROOT:?set MODEL_ROOT (pretrained model root)}"

DATA_ROOT="${DATA_ROOT:-${REPO}/../DEFT-RLVR-data/data}"
VAL_SRC="${VAL_FILE:-${DATA_ROOT}/causal_mcq_500_val.jsonl}"
TRAIN_FILE="${TRAIN_FILE:-${DATA_ROOT}/causal_mcq_rl_5000_frames_rubrics.jsonl}"   # val-only 不迭代 train, 但 grpo entry 需 train_files 存在
# mcq500_val 混了内部 H265 descriptor(250/500), verl 走 turbo_data 崩 → 滤成 mp4-only(同 RL smoke20 坑)
VAL_MP4="${ARTIFACT_ROOT}/causal_mcq_500_val_mp4only.jsonl"
mkdir -p "${ARTIFACT_ROOT}"
if [ ! -s "${VAL_MP4}" ] || [ "${VAL_SRC}" -nt "${VAL_MP4}" ]; then
  python3 "${REPO}/tools/data_pipeline/filter_mp4_only_rl_data.py" --input "${VAL_SRC}" --output "${VAL_MP4}"
fi
VAL_FILE="${VAL_MP4}"
OUT_ROOT="${OUT_ROOT:-${ARTIFACT_ROOT}/mcq500_valonly}"
DUMP_ROOT="${DUMP_ROOT:-${WORKSPACE}/verl_run/log/CausalMCQ-RL-Qwen3VL-8B}"   # grpo entry VALIDATION_DATA_DIR 的父
LOGDIR_ROOT="${DUMP_ROOT}"
VAL_N="${VAL_N:-8}"
VAL_MAX_SAMPLES="${VAL_MAX_SAMPLES:-500}"
VAL_BATCH_SIZE="${VAL_BATCH_SIZE:-500}"
MAX_QUESTIONS="${MAX_QUESTIONS:-500}"   # 与 VAL_MAX_SAMPLES 对齐; smoke 缩小
MAX_RESPONSE_LENGTH="${MAX_RESPONSE_LENGTH:-24576}"
ROLLOUT_MAX_MODEL_LEN="${ROLLOUT_MAX_MODEL_LEN:-65536}"
BLIND_MCQ_TURN_MAX_TOKENS="${BLIND_MCQ_TURN_MAX_TOKENS:-12000}"

[ -n "${CKPTS_OVERRIDE:-}" ] || { echo "CKPTS_OVERRIDE required: \"name1=/hf/path1 name2=/hf/path2 ...\"" >&2; exit 2; }
test -s "${VAL_FILE}" || { echo "VAL_FILE missing: ${VAL_FILE} (先解包 DEFT-RLVR-data.zip 到 ${REPO}/../DEFT-RLVR-data)" >&2; exit 1; }
test -s "${TRAIN_FILE}" || { echo "TRAIN_FILE missing: ${TRAIN_FILE}" >&2; exit 1; }
mkdir -p "${OUT_ROOT}"

LIST="$(echo "${CKPTS_OVERRIDE}" | tr ' ' '\n' | grep -v '^$')"
TOTAL=$(echo "${LIST}" | grep -c .)
echo "[valonly] VAL_FILE=${VAL_FILE} VAL_N=${VAL_N} MAX_QUESTIONS=${MAX_QUESTIONS} OUT=${OUT_ROOT} DUMP_ROOT=${DUMP_ROOT}"
echo "[valonly] ckpts:"; echo "${LIST}" | sed 's/^/  /'

i=0
while IFS= read -r line; do
  [ -z "${line// }" ] && continue
  i=$((i+1))
  name="${line%%=*}"; hf="${line#*=}"
  EXPR="MCQ500Val_${name}"
  DUMP="${LOGDIR_ROOT}/${EXPR}/validation/0.jsonl"
  echo "==================== [${i}/${TOTAL}] ${name} $(date '+%F %T') ===================="
  echo "  HF=${hf}"
  nlines=0; [ -f "${DUMP}" ] && nlines=$(wc -l < "${DUMP}" 2>/dev/null || echo 0)
  expect_lines=$(( MAX_QUESTIONS * VAL_N ))
  if [ "${nlines}" -ge "${expect_lines}" ]; then
    echo "  [skip] dump 已存在(${nlines} 行, 期望 ${expect_lines}), 跳过"
    continue
  fi
  [ -e "${hf}" ] || { echo "  [warn] HF 不存在, 跳过"; continue; }
  ray stop --force >/dev/null 2>&1 || true; sleep 2
  env \
    EXPR_NAME="${EXPR}" MODEL_BASE="${hf}" VAL_FILE="${VAL_FILE}" TRAIN_FILE="${TRAIN_FILE}" \
    VAL_ONLY=True VAL_BEFORE_TRAIN=True VAL_N="${VAL_N}" VAL_MAX_SAMPLES="${VAL_MAX_QUESTIONS:-${MAX_QUESTIONS}}" VAL_BATCH_SIZE="${VAL_BATCH_SIZE}" \
    CAUSAL_MCQ_RUBRIC_MODE=off CAUSAL_MCQ_JUDGE_URLS="" \
    NNODES=1 NUM_GPUS=16 ROLLOUT_N="${VAL_N}" \
    MAX_RESPONSE_LENGTH="${MAX_RESPONSE_LENGTH}" ROLLOUT_MAX_MODEL_LEN="${ROLLOUT_MAX_MODEL_LEN}" BLIND_MCQ_TURN_MAX_TOKENS="${BLIND_MCQ_TURN_MAX_TOKENS}" \
    ROLLOUT_GPU_MEMORY_UTILIZATION="${ROLLOUT_GPU_MEMORY_UTILIZATION:-0.9}" VERL_AGENT_LOOP_MAX_CONCURRENT_PER_WORKER="${VERL_AGENT_LOOP_MAX_CONCURRENT_PER_WORKER:-16}" \
    AGENT_LOOP_MANAGER_CLASS="tools.verl_agent_loops.node_local_routing.NodeLocalAgentLoopManager" \
    TRAJ_TOKEN_MAP="" TRAJ_TOKEN_SIMILARITY="" \
    TOTAL_TRAINING_STEPS=1 TOTAL_EPOCHS=1 SAVE_FREQ=100000 TEST_FREQ=-1 \
    bash "${REPO}/scripts/verl/grpo_causal_mcq_twoturn.sh" > "${OUT_ROOT}/${name}.log" 2>&1
  rc=$?
  echo "  run rc=${rc}"
  nlines=0; [ -f "${DUMP}" ] && nlines=$(wc -l < "${DUMP}" 2>/dev/null || echo 0)
  if [ "${nlines}" -lt "${expect_lines}" ]; then
    echo "  [error] dump 行数不足(${nlines}/${expect_lines}), 见 ${OUT_ROOT}/${name}.log"
  else
    echo "  [done] dump ${nlines} 行 -> ${DUMP}"
  fi
done <<< "${LIST}"

echo "==================== VAL-ONLY DUMP DONE $(date '+%F %T') ===================="
echo "dumps under: ${DUMP_ROOT}/MCQ500Val_<name>/validation/0.jsonl"
