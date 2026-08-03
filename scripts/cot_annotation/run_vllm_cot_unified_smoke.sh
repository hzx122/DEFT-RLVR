#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "$0")/../.." && pwd)"
cd "${ROOT_DIR}"
export PYTHONPATH="${ROOT_DIR}:${PYTHONPATH:-}"

source "${ROOT_DIR}/scripts/env/activate_autovla_py312.sh"

INPUT_JSONL="${INPUT_JSONL:-${ROOT_DIR}/outputs/vl_unified_12k_10k_k256/01_unified/qwen25vl_unified.jsonl}"
OUTPUT_DIR="${OUTPUT_DIR:-${ROOT_DIR}/outputs/cot_vllm_unified_smoke}"
LIMIT="${LIMIT:-8}"
BASE_URL="${BASE_URL:-}"
MODEL="${MODEL:-}"
API_KEY_ENV="${API_KEY_ENV:-}"
TEMPERATURE="${TEMPERATURE:-0.0}"
TOP_P="${TOP_P:-1.0}"
MAX_TOKENS="${MAX_TOKENS:-700}"
DRY_RUN="${DRY_RUN:-0}"

ARGS=(
  --input "${INPUT_JSONL}"
  --output-dir "${OUTPUT_DIR}"
  --temperature "${TEMPERATURE}"
  --top-p "${TOP_P}"
  --max-tokens "${MAX_TOKENS}"
  --overwrite
)
if [[ -n "${LIMIT}" && "${LIMIT}" != "0" ]]; then
  ARGS+=(--limit "${LIMIT}")
fi

if [[ "${DRY_RUN}" == "1" ]]; then
  ARGS+=(--dry-run)
else
  if [[ -z "${BASE_URL}" || -z "${MODEL}" ]]; then
    echo "BASE_URL and MODEL are required unless DRY_RUN=1" >&2
    exit 2
  fi
  ARGS+=(--base-url "${BASE_URL}" --model "${MODEL}")
  if [[ -n "${API_KEY_ENV}" ]]; then
    ARGS+=(--api-key-env "${API_KEY_ENV}")
  fi
fi

python3 tools/cot_annotation/annotate_vllm_unified.py "${ARGS[@]}"
