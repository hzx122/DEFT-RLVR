#!/bin/bash
REPO_ROOT="$(cd "$(dirname "$0")/../../.." && pwd)"
# Fix verl checkpoint keys for Qwen3.5 models trained with verl

set -eu

MODEL_PATH=$1

python3 "${REPO_ROOT}/third_party/verl/fix_checkpoint_keys.py" "${MODEL_PATH}"
