#!/usr/bin/env bash
# 起 Qwen3.5-397B-A17B teacher vLLM(本地单节点 16 张 PPU, 当前镜像 env)。
# 直接用镜像 /usr/local python 自带的 vllm 0.18.0+ppu2.0.0, 无内部 H265 依赖。
# distill 两轮标注用它当 teacher。
#
# 默认 full bf16(TP=16, 历史已在 8035 跑通); OOM 或要更快加载可设
#   TEACHER_QUANT=int4  -> 用 GPTQ-Int4(moe_wna16, TP=4/DP=4 4 副本, ~200GB)
# 起好写 endpoint.env(COT_BASE_URL/COT_MODEL/LOCAL_VLLM_TEACHER_API_KEY/VLLM_TEACHER_PID/LOG),
# 与既有 start_qwen3vl_vllm_teacher_local.sh 同款契约。
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "$0")/../.." && pwd)"
cd "${ROOT_DIR}"

MODEL_PATH="${MODEL_PATH:-${MODEL_ROOT:-/data/models}/Qwen3.5-397B-A17B}"
TEACHER_QUANT="${TEACHER_QUANT:-full}"   # full | int4
SERVED_MODEL_NAME="${SERVED_MODEL_NAME:-qwen35-397b-mcq-teacher}"
HOST="${HOST:-0.0.0.0}"
PORT="${PORT:-8035}"
API_KEY="${API_KEY:-EMPTY}"
GPUS="${GPUS:-0,1,2,3,4,5,6,7,8,9,10,11,12,13,14,15}"
IFS=',' read -r -a GPU_ARRAY <<< "${GPUS}"
MAX_MODEL_LEN="${MAX_MODEL_LEN:-40960}"
MAX_NUM_SEQS="${MAX_NUM_SEQS:-32}"
MAX_NUM_BATCHED_TOKENS="${MAX_NUM_BATCHED_TOKENS:-8192}"
GPU_MEMORY_UTILIZATION="${GPU_MEMORY_UTILIZATION:-0.90}"
LOG_DIR="${LOG_DIR:-${ROOT_DIR}/outputs/vllm_teacher_397b_logs}"
ENV_OUTPUT="${ENV_OUTPUT:-${LOG_DIR}/teacher_endpoint.env}"
PID_OUTPUT="${PID_OUTPUT:-${LOG_DIR}/teacher.pid}"
WAIT_SECONDS="${WAIT_SECONDS:-1800}"

if [[ ! -d "${MODEL_PATH}" ]]; then
  echo "MODEL_PATH does not exist: ${MODEL_PATH}" >&2; exit 1
fi
mkdir -p "${LOG_DIR}"
LOG_FILE="${LOG_FILE:-${LOG_DIR}/${SERVED_MODEL_NAME}_$(date '+%Y%m%d_%H%M%S').log}"

export CUDA_VISIBLE_DEVICES="${GPUS}"
export VLLM_WORKER_MULTIPROC_METHOD="${VLLM_WORKER_MULTIPROC_METHOD:-spawn}"
export PYTHONUNBUFFERED=1

cmd=(vllm serve "${MODEL_PATH}"
  --host "${HOST}" --port "${PORT}" --api-key "${API_KEY}"
  --served-model-name "${SERVED_MODEL_NAME}"
  --distributed-executor-backend mp
  --chat-template-content-format openai
  --allowed-local-media-path /
  --limit-mm-per-prompt '{"image":32,"video":3}'
  --generation-config vllm
  --max-model-len "${MAX_MODEL_LEN}"
  --max-num-seqs "${MAX_NUM_SEQS}"
  --max-num-batched-tokens "${MAX_NUM_BATCHED_TOKENS}"
  --gpu-memory-utilization "${GPU_MEMORY_UTILIZATION}"
  --trust-remote-code)

if [[ "${TEACHER_QUANT}" == "int4" ]]; then
  # Int4 回退: TP=4/DP=4(4 副本吞吐 4x), moe_wna16, enforce-eager, reasoning-parser qwen3
  TP="${TP:-4}"; DP="${DP:-4}"
  cmd+=( -tp "${TP}" -dp "${DP}"
    --no-async-scheduling --no-disable-nccl-for-dp-synchronization
    --quantization moe_wna16 --reasoning-parser qwen3 --enable-auto-tool-choice
    --mm-encoder-tp-mode data --mm-processor-cache-type shm
    --compilation_config.pass_config.fuse_allreduce_rms true
    --enforce-eager )
else
  # full bf16: TP=16 单副本
  TP="${TP:-${#GPU_ARRAY[@]}}"
  cmd+=( --tensor-parallel-size "${TP}" )
fi

setsid "${cmd[@]}" >"${LOG_FILE}" 2>&1 &
pid=$!
echo "${pid}" > "${PID_OUTPUT}"

deadline=$((SECONDS + WAIT_SECONDS))
until curl -fsS "http://127.0.0.1:${PORT}/v1/models" -H "Authorization: Bearer ${API_KEY}" >/dev/null 2>&1; do
  if ! kill -0 "${pid}" >/dev/null 2>&1; then
    echo "vLLM teacher exited early. See ${LOG_FILE}" >&2; exit 1
  fi
  if [[ "${SECONDS}" -gt "${deadline}" ]]; then
    echo "Timed out waiting for vLLM teacher. PID=${pid}, log=${LOG_FILE}" >&2; exit 1
  fi
  sleep 5
done

cat > "${ENV_OUTPUT}" <<EOF
COT_BASE_URL=http://127.0.0.1:${PORT}/v1
COT_MODEL=${SERVED_MODEL_NAME}
COT_API_KEY_ENV=LOCAL_VLLM_TEACHER_API_KEY
LOCAL_VLLM_TEACHER_API_KEY=${API_KEY}
VLLM_TEACHER_PID=${pid}
VLLM_TEACHER_LOG=${LOG_FILE}
EOF
cat "${ENV_OUTPUT}"
