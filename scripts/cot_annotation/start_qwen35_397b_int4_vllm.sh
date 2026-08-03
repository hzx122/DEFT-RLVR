#!/usr/bin/env bash
# 在 DLC 镜像自带 vllm 上起 Qwen3.5-397B-A17B-GPTQ-Int4(多模态 teacher)。
# vLLM serving configuration:
#   text_action_visual_consistency_local_vllm/start_vllm_server.sh
# Int4 量化(moe_wna16) + tp4/dp4(4 副本, 吞吐~4x) + 多模态。用镜像自带 vllm。
set -xeu

MODEL_PATH="${MODEL_PATH:-${PUBLIC_DATA_ROOT}/Qwen3.5-397B-A17B-GPTQ-Int4}"
TP="${TP:-4}"
DP="${DP:-4}"
MAX_MODEL_LEN="${MAX_MODEL_LEN:-32768}"
GPU_MEMORY_UTILIZATION="${GPU_MEMORY_UTILIZATION:-0.85}"
PORT="${PORT:-8920}"

vllm serve "${MODEL_PATH}" \
    -tp "${TP}" \
    -dp "${DP}" \
    --no-async-scheduling \
    --no-disable-nccl-for-dp-synchronization \
    --max-model-len "${MAX_MODEL_LEN}" \
    --allowed-local-media-path / \
    --quantization moe_wna16 \
    --reasoning-parser qwen3 \
    --tool-call-parser qwen3_coder \
    --enable-auto-tool-choice \
    --compilation_config.pass_config.fuse_allreduce_rms true \
    --mm-encoder-tp-mode data \
    --mm-processor-cache-type shm \
    --gpu-memory-utilization "${GPU_MEMORY_UTILIZATION}" \
    --trust-remote-code \
    --enforce-eager \
    --limit-mm-per-prompt '{"image":32,"video":3}' \
    --served-model-name "${SERVED_MODEL_NAME:-qwen35-397b-int4-teacher}" \
    --port "${PORT}"
