#!/usr/bin/env bash
# 数据构造重建链(纯离线步骤)。组织现有工具, 命令行覆盖所有路径与超参, 不写绝对路径。
#
# 链路:
#   [1] codebook K=8192               build_codebook_50w_k8192.sh      (env: WAYMO_VEC/INTERNAL_VEC)
#   [2] token similarity KxK          build_traj_token_similarity.py   (--codebook --output)
#   [3] MCQ 构建(oracle + hard neg)  build_traj_mcq.py                 (--input <oracle unified> --codebook-waypoints --sim-matrix)
#   [4] RL 数据(两轮盲选 verl)        build_causal_mcq_rl_data.py      (--input <1w MCQ> --holdout <hard100>)
#   [5] frame paths 注入             add_frame_paths_to_rl_data.py     (--input --output)
#   [6] mp4-only 过滤                 filter_mp4_only_rl_data.py       (--input --output)
#
# 不串进来的标注步骤(需先起 teacher vLLM, 见 README "标注步骤"章节):
#   - CoT 标注(teacher): scripts/cot_annotation/run_mcq_annotate_sharded.sh
#   - 蒸馏两轮标注(teacher): scripts/cot_annotation/run_distill_twoturn_annotate.sh
#   - rubric criteria 注入(judge): tools/data_pipeline/annotate_rubrics_for_rl_data.py
#
# 依赖内部原始数据(开源用户跑不通, 但脚本可组织复现):
#   - WAYMO_VEC/INTERNAL_VEC: 预提取 trajectory 向量 .npy(waymo + 内部)
#   - ORACLE_UNIFIED: 带 traj_token_id 的 unified jsonl(每条轨迹的 oracle codebook id)
#   - HARD100: hold-out hard100 题 jsonl(轨迹指纹去重防泄漏)
# 物化的 DEFT-RLVR-data 已含 CoT + rubric_criteria, 开源用户通常直接用物化数据跳过本链。
#
# 用法:
#   export PROJECT_ROOT=<含 envs/> ARTIFACT_ROOT=<可写根> MODEL_ROOT=<模型根> PUBLIC_DATA_ROOT=<公共数据根>
#   export ORACLE_UNIFIED=<oracle unified jsonl> HARD100=<hard100 jsonl>
#   bash scripts/data_pipeline/run_data_construction_pipeline.sh
set -euo pipefail

# ---- 自定位 + 激活 env(build_codebook_50w_k8192.sh 要求 AUTOVLA_* 占位符) ----
REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
WORKSPACE="${PROJECT_ROOT:?set PROJECT_ROOT (workspace containing envs/)}"
export ENVS_ROOT="${ENVS_ROOT:-${WORKSPACE}/envs}"
export ARTIFACT_ROOT="${ARTIFACT_ROOT:?set ARTIFACT_ROOT (writable output root)}"
export MODEL_ROOT="${MODEL_ROOT:?set MODEL_ROOT (activate_autovla_py312.sh requires it)}"
export PUBLIC_DATA_ROOT="${PUBLIC_DATA_ROOT:?set PUBLIC_DATA_ROOT (activate_autovla_py312.sh requires it)}"
# activate 要求 AUTOVLA_* 前缀变量, 这里映射(单点维护占位符)
export AUTOVLA_ARTIFACT_ROOT="${ARTIFACT_ROOT}"
export AUTOVLA_PUBLIC_DATA_ROOT="${PUBLIC_DATA_ROOT}"
export AUTOVLA_MODEL_ROOT="${MODEL_ROOT}"
# shellcheck disable=SC1091
source "${REPO}/scripts/env/activate_autovla_py312.sh"

# ---- 配置(env 可覆盖) ----
CODEBOOK_K="${CODEBOOK_K:-8192}"
SEED="${SEED:-42}"
CB_DIR="${ARTIFACT_ROOT}/traj_token_runs/codebook_50w_k${CODEBOOK_K}"
CB_NPY="${CB_DIR}/traj_codebook_K${CODEBOOK_K}.npy"
CB_WP="${CB_DIR}/traj_codebook_K${CODEBOOK_K}_waypoints.npy"
SIM_NPY="${CB_DIR}/traj_token_similarity_K${CODEBOOK_K}.npy"

ORACLE_UNIFIED="${ORACLE_UNIFIED:?set ORACLE_UNIFIED (oracle-annotated unified jsonl, internal)}"
HARD100="${HARD100:?set HARD100 (hold-out hard100 jsonl)}"
MCQ_POOL="${MCQ_POOL:-${CB_DIR}/mcq_pool_k${CODEBOOK_K}.jsonl}"
TRAIN_OUT="${TRAIN_OUT:-${ARTIFACT_ROOT}/causal_mcq_rl_${NUM_SAMPLES:-5000}_frames.jsonl}"   # 注: frames_rubrics 后续标注步骤产出
TRAIN_FRAMES="${TRAIN_FRAMES:-${ARTIFACT_ROOT}/causal_mcq_rl_${NUM_SAMPLES:-5000}_frames_all.jsonl}"
TRAIN_MP4="${TRAIN_MP4:-${ARTIFACT_ROOT}/causal_mcq_rl_${NUM_SAMPLES:-5000}_mp4only.jsonl}"
NUM_SAMPLES="${NUM_SAMPLES:-5000}"
NUM_FRAMES_PER_CAMERA="${NUM_FRAMES_PER_CAMERA:-4}"

mkdir -p "${CB_DIR}"

# ---- [1] codebook ----
if [ -s "${CB_NPY}" ] && [ -s "${CB_WP}" ]; then
  echo "[1/6] codebook exists, skip: ${CB_NPY}"
else
  echo "[1/6] build codebook K=${CODEBOOK_K}"
  export WAYMO_VEC="${WAYMO_VEC:-${ARTIFACT_ROOT}/waymo_e2e_traj/waymo_train_vectors.npy}"
  export INTERNAL_VEC="${INTERNAL_VEC:-${ARTIFACT_ROOT}/internal_traj/internal_train_vectors.npy}"
  export N_CLUSTERS="${CODEBOOK_K}"
  export SEED
  export SAVE_DIR="${CB_DIR}"
  bash "${REPO}/scripts/data_pipeline/build_codebook_50w_k8192.sh"
fi

# ---- [2] similarity ----
if [ -s "${SIM_NPY}" ]; then
  echo "[2/6] similarity exists, skip: ${SIM_NPY}"
else
  echo "[2/6] build token similarity"
  python3 "${REPO}/tools/traj_codebook/build_traj_token_similarity.py" \
    --codebook "${CB_NPY}" --output "${SIM_NPY}"
fi

# ---- [3] MCQ 构建 ----
if [ -s "${MCQ_POOL}" ]; then
  echo "[3/6] mcq pool exists, skip: ${MCQ_POOL}"
else
  echo "[3/6] build traj mcq (oracle + hard negatives)"
  python3 "${REPO}/tools/cot_annotation/build_traj_mcq.py" \
    --input "${ORACLE_UNIFIED}" --output "${MCQ_POOL}" \
    --codebook-waypoints "${CB_WP}" --sim-matrix "${SIM_NPY}" \
    --seed "${SEED}"
fi

# ---- [4] RL 数据(两轮盲选 verl) ----
if [ -s "${TRAIN_OUT}" ]; then
  echo "[4/6] rl data exists, skip: ${TRAIN_OUT}"
else
  echo "[4/6] build causal mcq rl data (n=${NUM_SAMPLES})"
  python3 "${REPO}/tools/data_pipeline/build_causal_mcq_rl_data.py" \
    --input "${MCQ_POOL}" --holdout "${HARD100}" --output "${TRAIN_OUT}" \
    --num-samples "${NUM_SAMPLES}"
fi

# ---- [5] frame paths 注入 ----
if [ -s "${TRAIN_FRAMES}" ]; then
  echo "[5/6] frame_paths exists, skip: ${TRAIN_FRAMES}"
else
  echo "[5/6] add frame_paths"
  python3 "${REPO}/tools/data_pipeline/add_frame_paths_to_rl_data.py" \
    --input "${TRAIN_OUT}" --output "${TRAIN_FRAMES}" \
    --num-frames-per-camera "${NUM_FRAMES_PER_CAMERA}"
fi

# ---- [6] mp4-only 过滤 ----
echo "[6/6] filter mp4-only"
python3 "${REPO}/tools/data_pipeline/filter_mp4_only_rl_data.py" \
  --input "${TRAIN_FRAMES}" --output "${TRAIN_MP4}"

echo
echo "数据构造离线链完成。产物:"
echo "  codebook:     ${CB_NPY}"
echo "  similarity:   ${SIM_NPY}"
echo "  mcq pool:     ${MCQ_POOL}"
echo "  rl mp4-only:  ${TRAIN_MP4}"
echo "下一步(标注, 需 teacher/judge vLLM): 见 README 标注步骤章节。"
