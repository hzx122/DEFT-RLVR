#!/usr/bin/env bash
# 本地分片并发跑通用 QA(MMFineReason 397b 重标)标注。
# N 个进程各连同一本地 397B vLLM(8035), 处理 line_idx % N == shard 的子集; 全完成后合并统计。
# 不做对错过滤(用户定 通用 400 只要格式有效); 仅参考性统计 GT 命中率。
set -euo pipefail
ROOT_DIR="$(cd "$(dirname "$0")/../.." && pwd)"
cd "${ROOT_DIR}"

source "${ROOT_DIR}/scripts/env/activate_autovla_py312.sh"

INPUT="${INPUT:?set INPUT(待标注 unified jsonl, --reannotate 产出)}"
OUTPUT_DIR="${OUTPUT_DIR:?set OUTPUT_DIR}"
NUM_SHARDS="${NUM_SHARDS:-8}"
BASE_URL="${BASE_URL:-http://127.0.0.1:8035/v1}"
MODEL="${MODEL:-qwen35-397b-mcq-teacher}"
API_KEY="${API_KEY:-EMPTY}"
MAX_TOKENS="${MAX_TOKENS:-4096}"
# 397B 啰嗦 thinking 模型, 单题生成较重; 默认超时拉大避免重试 re-prefill 死循环。
REQUEST_TIMEOUT="${REQUEST_TIMEOUT:-1800}"
RETRIES="${RETRIES:-2}"
TEMPERATURE="${TEMPERATURE:-0.7}"
TOP_P="${TOP_P:-0.9}"
LIMIT="${LIMIT:-0}"     # >0 时每分片只标前 N 条(smoke)
LIMIT_ARG=()
if [[ "${LIMIT}" -gt 0 ]]; then LIMIT_ARG=(--limit "${LIMIT}"); fi

ANN_DIR="${OUTPUT_DIR}/01_annotated"
mkdir -p "${ANN_DIR}"

echo "launching ${NUM_SHARDS} general-QA annotation shards -> ${BASE_URL} (${MODEL})"
pids=()
for ((s=0; s<NUM_SHARDS; s++)); do
  python3 tools/cot_annotation/annotate_vllm_general_qa.py \
    --input "${INPUT}" \
    --output-dir "${ANN_DIR}" \
    --base-url "${BASE_URL}" \
    --model "${MODEL}" \
    --api-key "${API_KEY}" \
    --max-tokens "${MAX_TOKENS}" \
    --request-timeout "${REQUEST_TIMEOUT}" \
    --retries "${RETRIES}" \
    --temperature "${TEMPERATURE}" \
    --top-p "${TOP_P}" \
    --num-shards "${NUM_SHARDS}" \
    --shard-index "${s}" \
    "${LIMIT_ARG[@]}" \
    --resume \
    > "${ANN_DIR}/shard_${s}.log" 2>&1 &
  pids+=($!)
done
echo "shard pids: ${pids[*]}"
fail=0
for pid in "${pids[@]}"; do
  if ! wait "${pid}"; then echo "shard pid ${pid} FAILED"; fail=1; fi
done
echo "all shards done (fail=${fail})"

echo "=== merge + stats ==="
MERGED="${OUTPUT_DIR}/annotated_general_all.jsonl"
cat "${ANN_DIR}"/annotated_general_shard*.jsonl > "${MERGED}" 2>/dev/null || \
  cat "${ANN_DIR}"/annotated_general.jsonl > "${MERGED}"
python3 - "${MERGED}" "${ANN_DIR}" <<'PY'
import json, sys, glob, os
merged, ann_dir = sys.argv[1], sys.argv[2]
n=0; gt_hit=0; gt_tot=0; empty=0
for line in open(merged):
    line=line.strip()
    if not line: continue
    r=json.loads(line); n+=1
    gpt=r["conversations"][1]["value"]
    if "<answer>" not in gpt: empty+=1
    h=r.get("metadata",{}).get("gt_hit")
    if h is not None:
        gt_tot+=1; gt_hit+=1 if h else 0
# 汇总各 shard summary 的 failed
failed=0
for f in glob.glob(os.path.join(ann_dir,"annotate_general_summary*.json")):
    failed+=json.load(open(f)).get("failed",0)
print(json.dumps({
  "merged": merged, "total_annotated": n, "missing_answer_tag": empty,
  "failed_shards_sum": failed,
  "gt_hit_reference": (gt_hit/gt_tot if gt_tot else None), "gt_total": gt_tot,
}, ensure_ascii=False, indent=2))
PY
echo "merged: ${MERGED}"
