#!/usr/bin/env bash
# A 阶段: 从 50w(514781) 预抽轨迹向量 npy 重建 K=8192 traj codebook。
# 复用 tools/traj_codebook/traj_codebook.py 的 build_codebook/write_outputs(新增 --input-format npy 分支)。
# 产物(跨实验复用)写独立目录 codebook_50w_k8192/: codebook(8192,20)+waypoints(8192,10,2)+metrics+manifest+assignments。
# 独立可单跑; 也被实验根脚本 scripts/experiments/traj10w_k8192_rationalize_sft.sh 调用。
set -xeu

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"

WAYMO_VEC="${WAYMO_VEC:-${ARTIFACT_ROOT}/waymo_e2e_traj/waymo_train_vectors.npy}"
INTERNAL_VEC="${INTERNAL_VEC:-${ARTIFACT_ROOT}/internal_traj/internal_train_vectors.npy}"
N_CLUSTERS="${N_CLUSTERS:-8192}"
SEED="${SEED:-42}"
SAVE_DIR="${SAVE_DIR:-${ARTIFACT_ROOT}/traj_token_runs/codebook_50w_k8192}"
# OpenBLAS 多线程在大 N KMeans 会 segfault, 限线程(沿用 repr capability 经验)
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-32}"
export OPENBLAS_NUM_THREADS="${OPENBLAS_NUM_THREADS:-32}"

set +u
source "${ROOT_DIR}/scripts/env/activate_autovla_py312.sh"
set -u

cd "${ROOT_DIR}"
python3 tools/traj_codebook/traj_codebook.py \
  --input-format npy \
  --data "${WAYMO_VEC}" "${INTERNAL_VEC}" \
  --n-clusters "${N_CLUSTERS}" \
  --n-samples 0 \
  --seed "${SEED}" \
  --save-dir "${SAVE_DIR}"

echo "[build_codebook_50w_k8192] done -> ${SAVE_DIR}/traj_codebook_K${N_CLUSTERS}.npy"
