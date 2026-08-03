#!/usr/bin/env bash
# 蒸馏两轮 teacher rollout 标注(独立 wrapper; 不含 SFT, SFT 见 run_distill_sft_local.sh)。
#
# 链路: 起 397B teacher vLLM → 分片并发调 annotate_distill_twoturn_local.py
#       (turn1 规划 → HIGH_LEVEL_DECISION; turn2 注入候选 → FINAL_CHOICE) → 合并 → 停 teacher。
# 输入: shipped 两轮 RL jsonl(causal_mcq_rl_*_frames_rubrics, 每条 prompt 含 <video> 占位 +
#       extra_info.options_prompt + frame_paths)。teacher 不知 oracle(GT-leak-free)。
# 输出: ${OUT_DIR}/01_annotated/annotated_distill_twoturn.jsonl(每条追加 distill_annotation.*)
#
# 与 run_distill_sft_smoke_local.sh 的区别: 只做标注阶段(步骤 1+2+2.5), 走占位符, 正式超参;
#   smoke 把标注+SFT 串一起且硬编码绝对路径。本脚本产物供 run_distill_sft_local.sh 做 SFT。
#
# 单节点 GPU 装不下 397B teacher + SFT, 故标注完即停 teacher 释放 GPU(关键!)。
#
# 用法:
#   export PROJECT_ROOT=<含 envs/> ARTIFACT_ROOT=<可写根> MODEL_ROOT=<模型根>
#   export INPUT=<shipped 两轮 RL jsonl>   # 默认指向 DEFT-RLVR-data 物化数据
#   bash scripts/cot_annotation/run_distill_twoturn_annotate.sh
#   # smoke: ANN_LIMIT=4 ANN_NUM_SHARDS=2 ... (小样本快验)
set -euo pipefail

REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
WORKSPACE="${PROJECT_ROOT:?set PROJECT_ROOT (workspace containing envs/)}"
export ENVS_ROOT="${ENVS_ROOT:-${WORKSPACE}/envs}"
export ARTIFACT_ROOT="${ARTIFACT_ROOT:?set ARTIFACT_ROOT (writable output root)}"
export MODEL_ROOT="${MODEL_ROOT:?set MODEL_ROOT (teacher/student model root)}"

# 可选: 若 env 里没有 vllm/torchrun, source activate(需 AUTOVLA_* 前缀, 见 activate_autovla_py312.sh)
if [ "${SOURCE_ACTIVATE:-0}" = "1" ]; then
  export AUTOVLA_ARTIFACT_ROOT="${ARTIFACT_ROOT}"
  export AUTOVLA_PUBLIC_DATA_ROOT="${PUBLIC_DATA_ROOT:-${MODEL_ROOT}}"
  export AUTOVLA_MODEL_ROOT="${MODEL_ROOT}"
  # shellcheck disable=SC1091
  source "${REPO}/scripts/env/activate_autovla_py312.sh"
fi

export PYTHONPATH="${REPO}:${REPO}/third_party/verl:${PYTHONPATH:-}"
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0,1,2,3,4,5,6,7,8,9,10,11,12,13,14,15}"
export TOKENIZERS_PARALLELISM=false
export TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD=true
export VLLM_WORKER_MULTIPROC_METHOD="${VLLM_WORKER_MULTIPROC_METHOD:-spawn}"

# ---- 输入/输出 ----
DATA_ROOT="${DATA_ROOT:-${REPO}/../DEFT-RLVR-data/data}"
INPUT="${INPUT:-${DATA_ROOT}/causal_mcq_rl_5000_frames_rubrics.jsonl}"
test -s "${INPUT}"
RUN_TAG="${RUN_TAG:-distill_annotate_$(date '+%Y%m%d_%H%M%S')}"
OUT_DIR="${OUT_DIR:-${ARTIFACT_ROOT}/${RUN_TAG}}"
mkdir -p "${OUT_DIR}"

# ---- teacher ----
TEACHER_MODEL_PATH="${TEACHER_MODEL_PATH:-${MODEL_ROOT}/Qwen3.5-397B-A17B}"
TEACHER_QUANT="${TEACHER_QUANT:-full}"   # full | int4(full OOM 时改 int4)
TEACHER_PORT="${TEACHER_PORT:-8035}"

# ---- 标注超参 ----
ANN_NUM_SHARDS="${ANN_NUM_SHARDS:-4}"
ANN_LIMIT="${ANN_LIMIT:-0}"                # 0 = 全量(smoke 设 4)
ANN_MAX_TOKENS="${ANN_MAX_TOKENS:-12000}"   # 397B thinking, 单段 ~8.5–10.8k, 8192 会截断
ANN_REQUEST_TIMEOUT="${ANN_REQUEST_TIMEOUT:-1800}"
ANN_TEMPERATURE="${ANN_TEMPERATURE:-1.0}"
ANN_TOP_P="${ANN_TOP_P:-0.95}"
ANN_MAX_FRAMES_PER_CAMERA="${ANN_MAX_FRAMES_PER_CAMERA:-4}"

TEACHER_LOG_DIR="${OUT_DIR}/teacher_logs"
mkdir -p "${TEACHER_LOG_DIR}"

echo "[annotate] REPO=${REPO} OUT=${OUT_DIR} teacher=${TEACHER_QUANT} input=${INPUT} shards=${ANN_NUM_SHARDS}"
test -d "${TEACHER_MODEL_PATH}" || { echo "teacher model not found: ${TEACHER_MODEL_PATH}" >&2; exit 1; }

# ---------- 1) 起 397B teacher ----------
TEACHER_QUANT="${TEACHER_QUANT}" MODEL_PATH="${TEACHER_MODEL_PATH}" \
  LOG_DIR="${TEACHER_LOG_DIR}" \
  GPUS="${CUDA_VISIBLE_DEVICES}" PORT="${TEACHER_PORT}" \
  bash "${REPO}/scripts/local/serve_qwen35_397b_teacher.sh"
TEACHER_PID_FILE="${TEACHER_LOG_DIR}/teacher.pid"
trap 'if [ -f "${TEACHER_PID_FILE}" ]; then kill -TERM -"$(cat "${TEACHER_PID_FILE}")" 2>/dev/null || true; echo "[annotate] teacher stopped"; fi' EXIT
# shellcheck disable=SC1091,SC2154
set +u; source "${TEACHER_LOG_DIR}/teacher_endpoint.env"; set -u   # COT_BASE_URL / COT_MODEL / LOCAL_VLLM_TEACHER_API_KEY

# ---------- 2) 两轮 teacher 标注(并发分片) ----------
ANN_DIR="${OUT_DIR}/01_annotated"; mkdir -p "${ANN_DIR}"
pids=()
for ((s=0; s<ANN_NUM_SHARDS; s++)); do
  python3 "${REPO}/tools/cot_annotation/annotate_distill_twoturn_local.py" \
    --input "${INPUT}" \
    --output-dir "${ANN_DIR}" \
    --base-url "${COT_BASE_URL}" --model "${COT_MODEL}" --api-key "${LOCAL_VLLM_TEACHER_API_KEY}" \
    --limit "${ANN_LIMIT}" --num-shards "${ANN_NUM_SHARDS}" --shard-index "${s}" \
    --max-tokens "${ANN_MAX_TOKENS}" --temperature "${ANN_TEMPERATURE}" --top-p "${ANN_TOP_P}" \
    --max-frames-per-camera "${ANN_MAX_FRAMES_PER_CAMERA}" \
    --request-timeout "${ANN_REQUEST_TIMEOUT}" --retries 2 \
    --resume \
    > "${ANN_DIR}/shard_${s}.log" 2>&1 &
  pids+=($!)
done
echo "[annotate] launched ${#pids[@]} shards"
fail=0
for pid in "${pids[@]}"; do wait "${pid}" || fail=1; done
[ "${fail}" -eq 0 ] || { echo "[annotate] some shard failed; see ${ANN_DIR}/shard_*.log" >&2; exit 1; }

# 合并
ANN_JSONL="${ANN_DIR}/annotated_distill_twoturn.jsonl"
cat "${ANN_DIR}"/annotated_distill_twoturn_shard*.jsonl 2>/dev/null > "${ANN_JSONL}" || \
  cat "${ANN_DIR}"/annotated_distill_twoturn.jsonl 2>/dev/null > "${ANN_JSONL}" || true
test -s "${ANN_JSONL}"
N_ANN="$(wc -l < "${ANN_JSONL}")"
echo "[annotate] annotated samples: ${N_ANN}"

# ---------- 3) 停 teacher 释放 GPU ----------
if [ -f "${TEACHER_PID_FILE}" ]; then
  kill -TERM -"$(cat "${TEACHER_PID_FILE}")" 2>/dev/null || true
  sleep 10
  pkill -9 -f "vllm serve.*Qwen3.5-397B" 2>/dev/null || true
  sleep 5
  echo "[annotate] teacher stopped (GPU freed)"
fi

echo
echo "蒸馏两轮标注完成。产物: ${ANN_JSONL}"
echo "下一步 SFT: ANN_JSONL=${ANN_JSONL} bash scripts/local/run_distill_sft_local.sh"
