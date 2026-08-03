#!/usr/bin/env bash
# 本地单节点 mcq500 开放评测 rubric judge 服务(Qwen3.6-35B-A3B, TP=16, port 8950)。
# 复用 参考流程 的 env + pynccl 补丁 + serve flags, 改 standalone
# (autovla_overlay_py312 env) + model 路径 env 占位 + setsid 脱离终端。
#
# judge 吃 turn-1 CoT 全文 + 9 帧(3 相机×3), 出 legacy4axis 四轴 YES/NO(指标1) + GT-aware
# 一致性(指标2主轨)。口径见 docs/mcq500开放推理评测.md。
# 换 judge 模型 → 绝对值变(脚本 model-agnostic via CAUSAL_MCQ_JUDGE_URLS)。
#
# 无绝对路径: JUDGE_MODEL_PATH 用户设(默认 ${MODEL_ROOT}/Qwen3.6-35B-A3B); PORT/GPU_MEM env 可覆盖。
# 用法(由 run_mcq500_open_eval_local.sh 调, 或手动):
#   source env; export MODEL_ROOT=<模型根>; JUDGE_MODEL_PATH=<judge 模型> PORT=8950 bash scripts/local/serve_mcq_judge_local.sh
set -euo pipefail

REPO="${AUTOVLA_REPO:-$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)}"
WORKSPACE="${PROJECT_ROOT:?set PROJECT_ROOT (workspace containing envs/)}"
VENV="${WORKSPACE}/envs/autovla_overlay_py312"
# shellcheck disable=SC1091
source "${VENV}/bin/activate"

JUDGE_MODEL_PATH="${JUDGE_MODEL_PATH:-${MODEL_ROOT:-${WORKSPACE}}/Qwen3.6-35B-A3B}"
PORT="${PORT:-8950}"
GPU_MEM="${GPU_MEM:-0.9}"
MAX_MODEL_LEN="${MAX_MODEL_LEN:-65536}"
[ -d "${JUDGE_MODEL_PATH}" ] || { echo "JUDGE_MODEL_PATH not found: ${JUDGE_MODEL_PATH}" >&2; exit 1; }

export VLLM_DISABLE_PYNCCL=0
export VLLM_NCCL_SO_PATH="${VLLM_NCCL_SO_PATH:-/usr/local/PPU_SDK/CUDA_SDK/targets/x86_64-linux/lib/libnccl.so.2}"
export VLLM_USE_NCCL_SYMM_MEM=0
export TORCHDYNAMO_DISABLE=1
export NCCL_DEBUG=WARN
export PYTHONFAULTHANDLER=1

# pynccl_wrapper NCCL window 过滤补丁(PPU vllm 专属; 非 PPU 环境可跳过)
python3 - <<'PY' || true
from pathlib import Path
wp = Path("/usr/local/lib/python3.12/site-packages/vllm/distributed/device_communicators/pynccl_wrapper.py")
if not wp.exists():
    raise SystemExit(0)
text = wp.read_text()
if "DLC_NCCL_WINDOW_SYMBOL_FILTER" not in text:
    text += '''

# DLC_NCCL_WINDOW_SYMBOL_FILTER
if not envs.VLLM_USE_NCCL_SYMM_MEM:
    NCCLLibrary.exported_functions = [
        func for func in NCCLLibrary.exported_functions
        if func.name not in ("ncclCommWindowRegister", "ncclCommWindowDeregister")
    ]
'''
    wp.write_text(text)
    print("[patch] wrote pynccl_wrapper NCCL window filter")
else:
    print("[patch] already present")
PY

echo "[judge] serving ${JUDGE_MODEL_PATH} TP=16 port=${PORT} (35B-A3B rubric judge)"
exec vllm serve "${JUDGE_MODEL_PATH}" \
    -tp 16 \
    --max-model-len "${MAX_MODEL_LEN}" \
    --limit-mm-per-prompt '{"image": 9}' \
    --allowed-local-media-path / \
    --reasoning-parser qwen3 \
    --mm-encoder-tp-mode data \
    --mm-processor-cache-type shm \
    --compilation_config.pass_config.fuse_allreduce_rms true \
    --gpu-memory-utilization "${GPU_MEM}" \
    --trust-remote-code \
    --enforce-eager \
    --enable-prefix-caching \
    --served-model-name default \
    --port "${PORT}"
