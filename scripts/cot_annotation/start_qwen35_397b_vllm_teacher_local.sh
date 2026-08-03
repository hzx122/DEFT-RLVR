#!/usr/bin/env bash
# Phase 0 (go/no-go): 把 Qwen3.5-397B-A17B 作为 MCQ-CoT teacher 拉起（vLLM, TP=16, 本地单节点）。
# 这是对 start_qwen3vl_vllm_teacher_local.sh 的薄 wrapper：只通过环境变量注入 397B 专属配置，
# 不修改旧 launcher，也不碰现有 qwen3-vl-8b teacher 链路（独立 PORT / SERVED_MODEL_NAME / LOG_DIR）。
set -euo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"

export MODEL_PATH="${MODEL_PATH:-${MODEL_ROOT}/Qwen3.5-397B-A17B}"
export SERVED_MODEL_NAME="${SERVED_MODEL_NAME:-qwen35-397b-mcq-teacher}"
export GPUS="${GPUS:-0,1,2,3,4,5,6,7,8,9,10,11,12,13,14,15}"
export PORT="${PORT:-8035}"
export MAX_MODEL_LEN="${MAX_MODEL_LEN:-40960}"
export MAX_NUM_SEQS="${MAX_NUM_SEQS:-32}"
export GPU_MEMORY_UTILIZATION="${GPU_MEMORY_UTILIZATION:-0.90}"
export LOG_DIR="${LOG_DIR:-${HERE}/../../outputs/vllm_teacher_397b_logs}"

exec bash "${HERE}/start_qwen3vl_vllm_teacher_local.sh"
