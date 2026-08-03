#!/usr/bin/env bash
# 本地起 397B Int4 rubric judge(单节点 16×PPU)。
# 复用 cot_annotation/start_qwen35_397b_int4_vllm.sh 的成熟 flags(tp4/dp4, moe_wna16, enforce-eager,
# mm-encoder-tp-mode data, limit-mm image=32...), 只注入 judge 专属 env:
#   MAX_MODEL_LEN=65536   (9 图高分辨率标注输入 ~40k, 32768 会 400; judge DLC 也用 65536)
#   SERVED_MODEL_NAME=default  (对齐 annotate/reward payload 的 model 字段)
#   PORT=8920            (与 DLC judge 同口, --judge-urls http://127.0.0.1:8920)
#   GPU_MEMORY_UTILIZATION=0.9
# 不碰系统 vllm: pynccl 补丁是 DLC 多节点 NCCL 专用(submit_causal_mcq_judge_dlc.py), 本地单节点不需要
# (本地起 397B Int4 早已跑通, 见 cot_annotation/start_qwen35_397b_int4_vllm.sh)。
set -euo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"
export MAX_MODEL_LEN="${MAX_MODEL_LEN:-65536}"
export SERVED_MODEL_NAME="${SERVED_MODEL_NAME:-default}"
export PORT="${PORT:-8920}"
export GPU_MEMORY_UTILIZATION="${GPU_MEMORY_UTILIZATION:-0.9}"
exec bash "${HERE}/../cot_annotation/start_qwen35_397b_int4_vllm.sh"
