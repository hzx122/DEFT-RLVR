#!/bin/bash
# Merge verl FSDP checkpoint when MODEL_PATH points to a huggingface directory

set -eu

MODEL_PATH=$1

if [ "$(basename "${MODEL_PATH}")" != "huggingface" ]; then
    exit 0
fi

LOCAL_DIR="$(dirname "${MODEL_PATH}")"
HF_DIR="${MODEL_PATH}"

echo "======== Merging: ${LOCAL_DIR} ========"
python3 -m verl.model_merger merge \
    --backend fsdp \
    --local_dir "${LOCAL_DIR}" \
    --target_dir "${HF_DIR}"
