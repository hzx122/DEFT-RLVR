#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
REPO_ROOT=$(cd "${SCRIPT_DIR}/.." && pwd)

MODEL_PATH=${MODEL_PATH:-/data/models/Qwen3-VL-2B-Instruct}
SERVED_MODEL_NAME=${SERVED_MODEL_NAME:-Qwen3-VL-2B-Instruct-local}
LMU_DATA_ROOT=${LMU_DATA_ROOT:-/data/vlmevalkit}
ALLOWED_LOCAL_MEDIA_PATH=${ALLOWED_LOCAL_MEDIA_PATH:-${LMU_DATA_ROOT}}
HOST=${HOST:-0.0.0.0}
PORT=${PORT:-8000}
API_KEY="${API_KEY:-${LMDEPLOY_API_KEY:?Set LMDEPLOY_API_KEY or API_KEY}}"

GPUS=${GPUS:-0,1,2,3,4,5,6,7,8,9,10,11,12,13,14,15}
IFS=',' read -r -a GPU_ARRAY <<< "${GPUS}"
VISIBLE_GPU_COUNT=${#GPU_ARRAY[@]}
TP_SIZE=${TP_SIZE:-${VISIBLE_GPU_COUNT}}

MAX_MODEL_LEN=${MAX_MODEL_LEN:-32768}
MAX_NUM_SEQS=${MAX_NUM_SEQS:-256}
MAX_NUM_BATCHED_TOKENS=${MAX_NUM_BATCHED_TOKENS:-8192}
GPU_MEMORY_UTILIZATION=${GPU_MEMORY_UTILIZATION:-0.9}
LIMIT_MM_PER_PROMPT=${LIMIT_MM_PER_PROMPT:-'{"image":32,"video":1}'}
MM_PROCESSOR_KWARGS=${MM_PROCESSOR_KWARGS:-}
DISTRIBUTED_EXECUTOR_BACKEND=${DISTRIBUTED_EXECUTOR_BACKEND:-mp}
LOG_DIR=${LOG_DIR:-${REPO_ROOT}/work_dirs/vllm_server_logs}
DETACH=${DETACH:-0}

if [[ ! -d "${MODEL_PATH}" ]]; then
    echo "Model path not found: ${MODEL_PATH}" >&2
    exit 1
fi

if [[ ! -d "${ALLOWED_LOCAL_MEDIA_PATH}" ]]; then
    echo "Allowed local media path not found: ${ALLOWED_LOCAL_MEDIA_PATH}" >&2
    exit 1
fi

if [[ "${TP_SIZE}" -ne "${VISIBLE_GPU_COUNT}" ]]; then
    echo "TP_SIZE (${TP_SIZE}) must equal visible GPU count (${VISIBLE_GPU_COUNT}) for this single-node script." >&2
    exit 1
fi

mkdir -p "${LOG_DIR}"
LOG_FILE=${LOG_FILE:-${LOG_DIR}/${SERVED_MODEL_NAME}_$(date +%Y%m%d_%H%M%S).log}

export CUDA_VISIBLE_DEVICES="${GPUS}"
export VLLM_WORKER_MULTIPROC_METHOD=${VLLM_WORKER_MULTIPROC_METHOD:-spawn}
export PYTHONUNBUFFERED=1

cmd=(
    vllm serve "${MODEL_PATH}"
    --host "${HOST}"
    --port "${PORT}"
    --api-key "${API_KEY}"
    --served-model-name "${SERVED_MODEL_NAME}"
    --tensor-parallel-size "${TP_SIZE}"
    --distributed-executor-backend "${DISTRIBUTED_EXECUTOR_BACKEND}"
    --chat-template-content-format openai
    --allowed-local-media-path "${ALLOWED_LOCAL_MEDIA_PATH}"
    --limit-mm-per-prompt "${LIMIT_MM_PER_PROMPT}"
    --generation-config vllm
    --max-model-len "${MAX_MODEL_LEN}"
    --max-num-seqs "${MAX_NUM_SEQS}"
    --max-num-batched-tokens "${MAX_NUM_BATCHED_TOKENS}"
    --gpu-memory-utilization "${GPU_MEMORY_UTILIZATION}"
    --trust-remote-code
)

if [[ -n "${MM_PROCESSOR_KWARGS}" ]]; then
    cmd+=(--mm-processor-kwargs "${MM_PROCESSOR_KWARGS}")
fi

echo "Starting vLLM server"
echo "  repo: ${REPO_ROOT}"
echo "  model_path: ${MODEL_PATH}"
echo "  served_model_name: ${SERVED_MODEL_NAME}"
echo "  host: ${HOST}"
echo "  port: ${PORT}"
echo "  gpus: ${GPUS}"
echo "  tp_size: ${TP_SIZE}"
echo "  allowed_local_media_path: ${ALLOWED_LOCAL_MEDIA_PATH}"
echo "  log_file: ${LOG_FILE}"

if [[ "${DETACH}" == "1" ]]; then
    nohup "${cmd[@]}" >"${LOG_FILE}" 2>&1 &
    echo "vLLM server started in background, pid=$!"
    echo "tail -f ${LOG_FILE}"
else
    exec "${cmd[@]}" 2>&1 | tee -a "${LOG_FILE}"
fi
