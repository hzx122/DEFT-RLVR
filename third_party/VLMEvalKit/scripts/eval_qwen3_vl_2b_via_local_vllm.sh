#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
REPO_ROOT=$(cd "${SCRIPT_DIR}/.." && pwd)
DATASET="${1:-${DATASET:-ERQA}}"
JUDGE_MODEL="${JUDGE_MODEL:-exact_matching}"
export LMUData=${LMUData:-/data/vlmevalkit}
mkdir -p "${LMUData}"
export FORCE_REBUILD_TSV="${FORCE_REBUILD_TSV:-1}"
export VLMEVAL_LOCAL_MEDIA="${LOCAL_MEDIA:-${VLMEVAL_LOCAL_MEDIA:-0}}"

cd "${REPO_ROOT}"
python run.py --data "${DATASET}" --model dlc_qwen3_vl_2b_instruct --api-nproc 16 --verbose --judge "${JUDGE_MODEL}"
