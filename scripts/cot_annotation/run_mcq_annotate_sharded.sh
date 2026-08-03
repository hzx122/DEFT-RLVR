#!/usr/bin/env bash
# 分片并发跑 MCQ 盲选标注：N 个进程各连同一 vLLM server 处理 line_idx % N == shard 的子集，
# 全部完成后合并 verify。用于大规模标注（每分片可 --resume 独立续跑）。
set -euo pipefail
ROOT_DIR="$(cd "$(dirname "$0")/../.." && pwd)"
cd "${ROOT_DIR}"

source "${ROOT_DIR}/scripts/env/activate_autovla_py312.sh"

MCQ_JSONL="${MCQ_JSONL:?set MCQ_JSONL}"
SIM_MATRIX="${SIM_MATRIX:?set SIM_MATRIX}"
OUTPUT_DIR="${OUTPUT_DIR:?set OUTPUT_DIR}"
NUM_SHARDS="${NUM_SHARDS:-8}"
COT_BASE_URL="${COT_BASE_URL:-http://127.0.0.1:8035/v1}"
COT_MODEL="${COT_MODEL:-qwen35-397b-mcq-teacher}"
COT_API_KEY="${COT_API_KEY:-EMPTY}"
MAX_FRAMES_PER_CAMERA="${MAX_FRAMES_PER_CAMERA:-4}"
MAX_TOKENS="${MAX_TOKENS:-12000}"
# 397B 是啰嗦 thinking 模型,单题需 ~8.5k–10.8k 生成 token;16 并发下 ~47 tok/s → ~210s。
# 默认 180s 会超时→重试→从头 re-prefill 死循环,故拉到 1800s。
REQUEST_TIMEOUT="${REQUEST_TIMEOUT:-1800}"
RETRIES="${RETRIES:-2}"
TEMPERATURE="${TEMPERATURE:-0.0}"
SOFT_THRESHOLD="${SOFT_THRESHOLD:-0.80}"
FILTER_MODE="${FILTER_MODE:-soft}"
COT_STYLE="${COT_STYLE:-autovla}"
COT_MODE="${COT_MODE:-direct}"
# 仅对 causal+isolated 生效：选 CAUSAL_ISOLATED_PLAN_VERSIONS 第 N 版 Part-1 因果引导(空=最新版)。
COT_PROMPT_VERSION="${COT_PROMPT_VERSION:-}"
PROMPT_VERSION_ARG=()
if [[ -n "${COT_PROMPT_VERSION}" ]]; then
  PROMPT_VERSION_ARG=(--prompt-version "${COT_PROMPT_VERSION}")
fi
# 关 teacher thinking（透传 enable_thinking=false）。NO_THINK=1 启用；默认保持 think 不变。
NO_THINK="${NO_THINK:-0}"
NO_THINK_ARG=()
if [[ "${NO_THINK}" == "1" ]]; then
  NO_THINK_ARG=(--no-think)
fi

COT_DIR="${OUTPUT_DIR}/06_cot_mcq_vllm"
VERIFY_DIR="${OUTPUT_DIR}/07_verify"
FILTERED_JSONL="${OUTPUT_DIR}/08_filtered/filtered_mcq.jsonl"
mkdir -p "${COT_DIR}"

echo "launching ${NUM_SHARDS} annotation shards ..."
pids=()
for ((s=0; s<NUM_SHARDS; s++)); do
  python3 tools/cot_annotation/annotate_vllm_mcq.py \
    --input "${MCQ_JSONL}" \
    --output-dir "${COT_DIR}" \
    --base-url "${COT_BASE_URL}" \
    --model "${COT_MODEL}" \
    --api-key "${COT_API_KEY}" \
    --max-frames-per-camera "${MAX_FRAMES_PER_CAMERA}" \
    --max-tokens "${MAX_TOKENS}" \
    --request-timeout "${REQUEST_TIMEOUT}" \
    --retries "${RETRIES}" \
    --temperature "${TEMPERATURE}" \
    --num-shards "${NUM_SHARDS}" \
    --shard-index "${s}" \
    --cot-style "${COT_STYLE}" \
    --cot-mode "${COT_MODE}" \
    "${PROMPT_VERSION_ARG[@]}" \
    "${NO_THINK_ARG[@]}" \
    --resume \
    > "${COT_DIR}/shard_${s}.log" 2>&1 &
  pids+=($!)
done
echo "shard pids: ${pids[*]}"
fail=0
for pid in "${pids[@]}"; do
  if ! wait "${pid}"; then echo "shard pid ${pid} FAILED"; fail=1; fi
done
echo "all shards done (fail=${fail})"

echo "=== merge verify (strict/soft) + filter ==="
python3 tools/cot_annotation/verify_traj_mcq.py \
  --input "${COT_DIR}" \
  --output-dir "${VERIFY_DIR}" \
  --sim-matrix "${SIM_MATRIX}" \
  --soft-threshold "${SOFT_THRESHOLD}" \
  --filter-mode "${FILTER_MODE}" \
  --emit-filtered \
  --filtered-output "${FILTERED_JSONL}"
echo "verify report: ${VERIFY_DIR}/verify_report.json"

#可视化：生成静态 HTML viewer（场景多视角图 + 6 候选轨迹俯视图 + teacher CoT + strict/soft 判定）
BUILD_VIEWER="${BUILD_VIEWER:-1}"
if [[ "${BUILD_VIEWER}" == "1" ]]; then
  VIEWER_DIR="${OUTPUT_DIR}/10_viewer"
  python3 tools/cot_annotation/build_mcq_viewer.py \
    --annotated "${COT_DIR}" \
    --output-dir "${VIEWER_DIR}" \
    --soft-threshold "${SOFT_THRESHOLD}"
  echo "viewer: ${VIEWER_DIR}/index.html （python3 -m http.server 起服务浏览）"
fi
