#!/usr/bin/env bash
# mcq500 开放推理评测 chain entry(本地单节点 16 卡, standalone, 顺序复用 16 卡)。
#
# 单节点按以下顺序运行：
# 1. val-only dump(per ckpt 两轮盲选 VAL_N=8, 调 run_mcq500_valonly_local.sh)
# 2. 杀学生 vLLM 释放 16 卡(ray stop + pkill + 轮询显存归零)
# 3. setsid 起 35B-A3B rubric judge(port 8950, /v1/models 200 即就绪)
# 4. open-eval(eval_mcq500_turn1_hld_quality.py --ckpts --dump-dir --out-root, judge URL=127.0.0.1:8950)
#    出指标1 CoT rubric(4轴) + 指标2 cons(GT-aware judge)/bucket(离线) + 参考列 turn2_acc
# 5. 杀 judge 释放卡
#
# 无绝对路径: PROJECT_ROOT/ARTIFACT_ROOT/MODEL_ROOT 占位; REPO 自定位; JUDGE_MODEL_PATH 默认
# ${MODEL_ROOT}/Qwen3.6-35B-A3B。CKPTS_OVERRIDE="name1=/hf1 name2=/hf2"(空格); OPEN_EVAL_CKPTS 留空则用全部 name。
#
# 用法:
#   export PROJECT_ROOT=<含 envs/> ARTIFACT_ROOT=<可写输出根> MODEL_ROOT=<模型根>
#   export CKPTS_OVERRIDE="base8b=${MODEL_ROOT}/Qwen3-VL-8B-Instruct"
#   bash scripts/eval/run_mcq500_open_eval_local.sh                     # 全量 500×8
#   VAL_N=2 MAX_QUESTIONS=5 bash scripts/eval/run_mcq500_open_eval_local.sh  # smoke
set -euo pipefail

REPO="${AUTOVLA_REPO:-$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)}"
export AUTOVLA_REPO="${REPO}"
WORKSPACE="${PROJECT_ROOT:?set PROJECT_ROOT (workspace containing envs/)}"
export ENVS_ROOT="${ENVS_ROOT:-${WORKSPACE}/envs}"
export ARTIFACT_ROOT="${ARTIFACT_ROOT:?set ARTIFACT_ROOT (writable output root)}"
export MODEL_ROOT="${MODEL_ROOT:?set MODEL_ROOT (pretrained model root)}"

[ -n "${CKPTS_OVERRIDE:-}" ] || { echo "CKPTS_OVERRIDE required: \"name1=/hf1 name2=/hf2 ...\"" >&2; exit 2; }

# open-eval 的 ckpt name(逗号); 留空则从 CKPTS_OVERRIDE 取全部 name
if [ -z "${OPEN_EVAL_CKPTS:-}" ]; then
  OPEN_EVAL_CKPTS="$(echo "${CKPTS_OVERRIDE}" | tr ' ' '\n' | sed 's/=.*//' | grep -v '^$' | paste -sd, -)"
fi
OPEN_EVAL_OUT_ROOT="${OPEN_EVAL_OUT_ROOT:-${ARTIFACT_ROOT}/mcq500_open_eval}"
JUDGE_MODEL_PATH="${JUDGE_MODEL_PATH:-${MODEL_ROOT}/Qwen3.6-35B-A3B}"
JUDGE_PORT="${JUDGE_PORT:-8950}"
DUMP_ROOT="${DUMP_ROOT:-${WORKSPACE}/verl_run/log/CausalMCQ-RL-Qwen3VL-8B}"
MAX_QUESTIONS="${MAX_QUESTIONS:-500}"
MAX_SAMPLES="${MAX_SAMPLES:-8}"
WORKERS="${WORKERS:-32}"
mkdir -p "${OPEN_EVAL_OUT_ROOT}"

# ---------- 公共: 杀 vllm + 轮询显存释放 ----------
free_gpus() {
  ray stop --force >/dev/null 2>&1 || true
  pkill -9 -f "vllm" 2>/dev/null || true
  pkill -9 -f "EngineCore" 2>/dev/null || true
  pkill -9 -f "ApiServer" 2>/dev/null || true
  pkill -9 -f "vllm.entrypoints" 2>/dev/null || true
  for gpid in $(nvidia-smi --query-compute-apps=pid --format=csv,noheader 2>/dev/null | tr -d ' '); do
    [ -n "${gpid}" ] && kill -9 "${gpid}" 2>/dev/null || true
  done
  local _w=0
  while [ "${_w}" -lt 420 ]; do
    local min_free; min_free=$(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits 2>/dev/null | tr -d ' ' | sort -n | head -1)
    [ -z "${min_free}" ] && min_free=0
    if [ "${min_free}" -ge 81920 ]; then echo "[gpu] min free=${min_free}MiB, proceed"; break; fi
    echo "[gpu] min free=${min_free}MiB < 81920, waited ${_w}s ..."
    sleep 10; _w=$((_w+10))
  done
}

echo "==================== [stage1] mcq500 val-only dump ===================="
export CKPTS_OVERRIDE
bash "${REPO}/scripts/eval/run_mcq500_valonly_local.sh"

echo "==================== [stage2] 释放学生 vLLM 16 卡 ===================="
free_gpus

echo "==================== [stage3] 起 35B-A3B rubric judge (port ${JUDGE_PORT}) ===================="
JUDGE_LOG="${OPEN_EVAL_OUT_ROOT}/judge.log"
setsid bash -c "PROJECT_ROOT='${WORKSPACE}' MODEL_ROOT='${MODEL_ROOT}' JUDGE_MODEL_PATH='${JUDGE_MODEL_PATH}' PORT='${JUDGE_PORT}' bash '${REPO}/scripts/local/serve_mcq_judge_local.sh' > '${JUDGE_LOG}' 2>&1" &
JUDGE_PGID=$!
# 等 /v1/models 200(最多 ~30min)
deadline=$((SECONDS + 1800))
until curl -fsS "http://127.0.0.1:${JUDGE_PORT}/v1/models" >/dev/null 2>&1; do
  sleep 10
  [ "${SECONDS}" -gt "${deadline}" ] && { echo "[FATAL] judge timeout, see ${JUDGE_LOG}" >&2; exit 1; }
done
echo "[judge] ready (port ${JUDGE_PORT})"

echo "==================== [stage4] open-eval (rubric/cons/bucket) ===================="
export CAUSAL_MCQ_JUDGE_URLS="http://127.0.0.1:${JUDGE_PORT}"   # chat_with_retry 自动加 /v1/chat/completions, 勿带 /v1
VENV="${WORKSPACE}/envs/autovla_overlay_py312"
# shellcheck disable=SC1091
source "${VENV}/bin/activate"
export PYTHONPATH="${REPO}:${REPO}/third_party/verl:${PYTHONPATH:-}"
python3 "${REPO}/tools/analysis/eval_mcq500_turn1_hld_quality.py" \
  --ckpts "${OPEN_EVAL_CKPTS}" \
  --dump-dir "${DUMP_ROOT}" \
  --out-root "${OPEN_EVAL_OUT_ROOT}" \
  --max-questions "${MAX_QUESTIONS}" \
  --max-samples "${MAX_SAMPLES}" \
  --workers "${WORKERS}" \
  2>&1 | tee "${OPEN_EVAL_OUT_ROOT}/open_eval.log"
echo "[open-eval] summary -> ${OPEN_EVAL_OUT_ROOT}/turn1_hld_eval_summary.json"

echo "==================== [stage5] 杀 judge 释放卡 ===================="
kill -TERM -"${JUDGE_PGID}" 2>/dev/null || true
free_gpus
echo "==================== MCQ500 OPEN EVAL DONE $(date '+%F %T') ===================="
echo "产物: ${OPEN_EVAL_OUT_ROOT}/{turn1_hld_eval_raw.jsonl, turn1_hld_eval_summary.json}"
