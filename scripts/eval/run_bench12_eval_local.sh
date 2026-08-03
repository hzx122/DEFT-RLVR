#!/usr/bin/env bash
# 12-bench 基础视觉能力评测(本地单节点 16 卡, standalone)。
#
# 链路: autovla_overlay_py312 env + vendored VLMEvalKit + vendored verl ->
#   逐模型: verl FSDP ckpt->HF merge(若 RL ckpt) -> vLLM DP16 serve ->
#   run_all_benchmarks(12 个空间/3D benchmark) -> organize_results -> kill vLLM + 轮询显存释放 ->
#   末尾汇总各模型 overall.json。
#
# 评测配置：n=1 greedy、不带 CoT
# (VLMEVAL_TEXT_ACTION_COT_PROMPT=0)、vllm_params max_tokens 32768 / enable_thinking false、
# 可通过环境变量指定数据目录。
# 配置: PROJECT_ROOT/ARTIFACT_ROOT/MODEL_ROOT 用户设(${VAR:?required}); REPO 自定位;
#   LMUData/DA2K_ROOT/REFSPATIAL_ROOT/VIEWSPATIAL_ROOT 用户设(数据根, 缺则该 bench skip)。
#
# 用法:
#   export PROJECT_ROOT=<含 envs/> ARTIFACT_ROOT=<可写输出根> MODEL_ROOT=<模型根>
#   export LMUData=<可写 benchmark TSV 缓存根>
#   export MODELS_SPEC="base=${MODEL_ROOT}/Qwen3-VL-8B-Instruct"   # name=hf_path;name=hf_path;...
#   bash scripts/eval/run_bench12_eval_local.sh                   # 全 12 bench
#   BENCHMARKS=ERQA bash scripts/eval/run_bench12_eval_local.sh   # 只跑 ERQA(smoke)
set -euo pipefail

# ---- 自定位 repo ----
REPO="${AUTOVLA_REPO:-$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)}"
export AUTOVLA_REPO="${REPO}"
WORKSPACE="${PROJECT_ROOT:?set PROJECT_ROOT to the workspace dir that contains envs/}"
export ENVS_ROOT="${ENVS_ROOT:-${WORKSPACE}/envs}"
export ARTIFACT_ROOT="${ARTIFACT_ROOT:?set ARTIFACT_ROOT (writable output root)}"
export MODEL_ROOT="${MODEL_ROOT:?set MODEL_ROOT (pretrained model root)}"

# ---- env(autovla_overlay_py312, standalone; 同 grpo entry 直接 activate) ----
VENV="${WORKSPACE}/envs/autovla_overlay_py312"
[ -f "${VENV}/bin/activate" ] || { echo "env not found: ${VENV}/bin/activate (set PROJECT_ROOT to the workspace containing envs/)" >&2; exit 1; }
# shellcheck disable=SC1091
source "${VENV}/bin/activate"
export PYTHONPATH="${REPO}:${REPO}/third_party/verl:${REPO}/third_party/VLMEvalKit:${VENV}/lib/python3.12/site-packages:${PYTHONPATH:-}"
export TOKENIZERS_PARALLELISM=false
export VLLM_WORKER_MULTIPROC_METHOD="${VLLM_WORKER_MULTIPROC_METHOD:-spawn}"

# ---- VLMEvalKit ----
VLMEVALKIT="${REPO}/third_party/VLMEvalKit"
export VLMEVAL_TEXT_ACTION_COT_PROMPT="${VLMEVAL_TEXT_ACTION_COT_PROMPT:-0}"   # 不带 CoT(同 doc 口径)
export LMUData="${LMUData:?set LMUData (writable VLMEvalKit TSV cache root; 公开 bench 自动从 HF 下到此)}"
export DA2K_ROOT="${DA2K_ROOT:-}"               # 缺则 DA-2K bench skip
export REFSPATIAL_ROOT="${REFSPATIAL_ROOT:-}"   # 缺则 RefSpatial×3 bench skip
export VIEWSPATIAL_ROOT="${VIEWSPATIAL_ROOT:-}" # 缺则 ViewSpatialBench skip
export FORCE_REBUILD_TSV="${FORCE_REBUILD_TSV:-1}"
BENCHMARKS="${BENCHMARKS:-}"                    # 空=全 12; 否则只跑指定(空格分隔)
OUTPUT_BASE="${OUTPUT_BASE:-${ARTIFACT_ROOT}/bench}"
EXPR_NAME="${EXPR_NAME:-Bench12Eval}"
JOBS="${JOBS:-4}"
VLLM_PORT="${VLLM_PORT:-8000}"
MAX_MODEL_LEN="${MAX_MODEL_LEN:-131072}"
MAX_TOKENS="${MAX_TOKENS:-32768}"
# vLLM 并行: 默认 TP=16/DP=1(纯 TP, 无 DP engine, 最稳; 同 teacher serve 已验证)。
# 需吞吐且 env 支持时可设 VLLM_TP=1 VLLM_DP=16。
VLLM_TP="${VLLM_TP:-16}"
VLLM_DP="${VLLM_DP:-1}"

[ -n "${MODELS_SPEC:-}" ] || { echo "MODELS_SPEC required: \"name1=hf_path1;name2=hf_path2;...\"" >&2; exit 2; }
[ -d "${VLMEVALKIT}" ] || { echo "vendored VLMEvalKit missing: ${VLMEVALKIT}" >&2; exit 1; }

# ---- 1) 装 VLMEvalKit(--no-deps; 缺依赖时手动 pip install -r requirements.txt) ----
cd "${VLMEVALKIT}"
if ! python3 -c "import vlmeval" 2>/dev/null; then
  pip install --no-deps -e . >/dev/null 2>&1 || { echo "[warn] pip install -e VLMEvalKit failed; trying requirements"; pip install -r requirements.txt && pip install --no-deps -e . ; }
fi
# vllm_params.json(max_tokens 32768 / enable_thinking false) + 注入
cat > vllm_params.json <<EOF
{
  "temperature": 0.7, "top_p": 0.8, "top_k": 20, "min_p": 0.0,
  "presence_penalty": 1.5, "repetition_penalty": 1.0,
  "max_tokens": ${MAX_TOKENS},
  "chat_template_kwargs": {"enable_thinking": false},
  "retry": 10, "timeout": 2200
}
EOF
python3 utils/update_vllm_config.py vllm_params.json || echo "[warn] update_vllm_config failed (continue)"

# ---- 2) 逐模型 serve + 跑 benchmark ----
SUMMARY="${OUTPUT_BASE}/overall_summary.json"
mkdir -p "${OUTPUT_BASE}"
RESULT_LIST="${OUTPUT_BASE}/.result_dirs.txt"
: > "${RESULT_LIST}"

OLD_IFS="${IFS}"
IFS=';'
for pair in ${MODELS_SPEC}; do
  IFS="${OLD_IFS}"
  [ -z "${pair}" ] && { IFS=';'; continue; }
  NAME="${pair%%=*}"
  HF="${pair#*=}"
  RESULT_DIR="${OUTPUT_BASE}/${NAME}"
  echo "================ BENCH model=${NAME} hf=${HF} ================"
  if [ ! -d "${HF}" ]; then echo "[skip] HF missing: ${HF}"; IFS=';'; continue; fi
  mkdir -p "${RESULT_DIR}"
  echo "${NAME}:${RESULT_DIR}" >> "${RESULT_LIST}"

  # verl FSDP ckpt -> HF merge(仅 RL ckpt: basename==huggingface; base HF 模型跳过)
  bash "${VLMEVALKIT}/utils/merge_verl_checkpoint.sh" "${HF}" || true
  bash "${VLMEVALKIT}/utils/fix_verl_checkpoint.sh" "${HF}" || true

  rm -rf "${VLMEVALKIT}/outputs"

  # 起 vLLM(默认 TP=16/DP=1 纯 TP; OpenAI API localhost:${VLLM_PORT}, served=default)
  vllm serve "${HF}" \
    --served-model-name default \
    --port "${VLLM_PORT}" \
    --tensor-parallel-size "${VLLM_TP}" \
    --data-parallel-size "${VLLM_DP}" \
    --max-model-len "${MAX_MODEL_LEN}" \
    --enable-log-requests \
    >&2 &
  VLLM_PID=$!
  bash "${VLMEVALKIT}/utils/wait_for_vllm.sh" "${VLLM_PID}" "http://localhost:${VLLM_PORT}/health"

  # 跑 benchmark(空=全 12; 数据缺的 bench 内部 fail+warn)
  run_benchmarks() {
    if [ -z "${BENCHMARKS}" ]; then
      bash "${VLMEVALKIT}/utils/scripts/run_all_benchmarks.sh" -j "${JOBS}" || echo "[warn] some bench failed for ${NAME}"
    else
      bash "${VLMEVALKIT}/utils/scripts/run_multi_benchmarks.sh" -j "${JOBS}" "${BENCHMARKS}" || echo "[warn] some bench failed for ${NAME}"
    fi
  }
  run_benchmarks || true

  # 整理结果到该模型 RESULT_DIR
  python3 "${VLMEVALKIT}/utils/organize_results.py" "${VLMEVALKIT}" "${RESULT_DIR}" || echo "[warn] organize failed for ${NAME}"

  # ---- kill vLLM + 轮询显存释放(复用 entry: 避免下个模型 EADDRINUSE/显存不足) ----
  kill -TERM "${VLLM_PID}" 2>/dev/null || true
  kill -TERM -"${VLLM_PID}" 2>/dev/null || true
  sleep 3
  pkill -9 -f "vllm" 2>/dev/null || true
  pkill -9 -f "EngineCore" 2>/dev/null || true
  pkill -9 -f "ApiServer" 2>/dev/null || true
  pkill -9 -f "vllm.entrypoints" 2>/dev/null || true
  wait "${VLLM_PID}" 2>/dev/null || true
  _n=0
  while [ "${_n}" -lt 60 ]; do
    _leftover=""
    pgrep -f "vllm" >/dev/null 2>&1 && _leftover=1
    pgrep -f "EngineCore" >/dev/null 2>&1 && _leftover=1
    pgrep -f "ApiServer" >/dev/null 2>&1 && _leftover=1
    [ -z "${_leftover}" ] && break
    sleep 2; _n=$((_n+1))
    pkill -9 -f "vllm" 2>/dev/null || true
    pkill -9 -f "EngineCore" 2>/dev/null || true
    pkill -9 -f "ApiServer" 2>/dev/null || true
  done
  [ "${_n}" -ge 60 ] && echo "[warn] vllm procs still alive after 120s, next serve may EADDRINUSE"
  # 等显存释放(进程退≠VRAM释放; 主动 kill 占卡 compute-apps + 轮询 min free)
  FREE_THRESH_MIB="${BENCH_FREE_THRESH_MIB:-81920}"
  WAIT_MAX_S="${BENCH_VRAM_WAIT_MAX_S:-420}"
  _w=0
  while [ "${_w}" -lt "${WAIT_MAX_S}" ]; do
    for gpid in $(nvidia-smi --query-compute-apps=pid --format=csv,noheader 2>/dev/null | tr -d ' '); do
      [ -n "${gpid}" ] && kill -9 "${gpid}" 2>/dev/null || true
    done
    min_free=$(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits 2>/dev/null | tr -d ' ' | sort -n | head -1)
    [ -z "${min_free}" ] && min_free=0
    if [ "${min_free}" -ge "${FREE_THRESH_MIB}" ]; then
      echo "[vram] min free=${min_free}MiB >= ${FREE_THRESH_MIB}MiB after ${_w}s, proceed"; break
    fi
    echo "[vram] min free=${min_free}MiB < ${FREE_THRESH_MIB}MiB, waited ${_w}s ..."
    sleep 10; _w=$((_w+10))
  done
  IFS=';'
done
IFS="${OLD_IFS}"

# ---- 3) 汇总各模型 overall.json ----
python3 - "${SUMMARY}" "${RESULT_LIST}" <<'PY'
import json, sys, os
summary, result_list = sys.argv[1], sys.argv[2]
all_models = {}
for line in open(result_list):
    line = line.strip()
    if not line: continue
    name, rdir = line.split(":", 1)
    ov = os.path.join(rdir, "overall.json")
    try: all_models[name] = json.load(open(ov))
    except Exception as e: all_models[name] = {"_error": str(e)}
json.dump(all_models, open(summary, "w"), ensure_ascii=False, indent=2)
print("=== overall summary ===")
print(json.dumps(all_models, ensure_ascii=False, indent=2))
print(f"[summary] -> {summary}")
PY

echo "==== bench12 multi-model eval done. summary: ${SUMMARY} ===="
