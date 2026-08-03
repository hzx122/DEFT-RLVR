#!/usr/bin/env bash
# 蒸馏 SFT 训练入口。
#
# 链路(标注已完成, 不在本脚本起 teacher; 标注见 run_distill_twoturn_annotate.sh):
#   [1] RL-annotated → VL-unified SFT jsonl   rl_distill_to_sft_unified.py
#   [2] VL-unified → verl SFT parquet          vl_unified_to_verl.py --target sft --serialize-cols --merge-system
#   [3] torchrun verl.trainer.sft_trainer(8B FSDP) → checkpoint + TB
# 复用既有 tools/verl_sft/distill_sft_dataset.py(custom_cls, 不改); 8B 用 verl 原生 sft_trainer;
#   4B 学生改 SFT_MODULE=tools.verl_sft.run_sft_distill(启用 qwen3.5 rope monkeypatch)。
#
# 用法(标注产物从 run_distill_twoturn_annotate.sh 来):
#   export PROJECT_ROOT=<含 envs/> ARTIFACT_ROOT=<可写根> MODEL_ROOT=<模型根>
#   export ANN_JSONL=<.../01_annotated/annotated_distill_twoturn.jsonl>
#   bash scripts/local/run_distill_sft_local.sh
#   # 4B 学生: SFT_MODULE=tools.verl_sft.run_sft_distill STUDENT_MODEL=<4B HF> bash ...
set -euo pipefail

# ---- 自定位 repo(本仓库) ----
REPO="${AUTOVLA_REPO:-$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)}"
WORKSPACE="${PROJECT_ROOT:?set PROJECT_ROOT (workspace containing envs/)}"
export ENVS_ROOT="${ENVS_ROOT:-${WORKSPACE}/envs}"
export ARTIFACT_ROOT="${ARTIFACT_ROOT:?set ARTIFACT_ROOT (writable output root)}"
export MODEL_ROOT="${MODEL_ROOT:?set MODEL_ROOT (student model root)}"

# 可选 source activate(镜像自带 torchrun/vllm 时可跳过)
if [ "${SOURCE_ACTIVATE:-0}" = "1" ]; then
  export AUTOVLA_ARTIFACT_ROOT="${ARTIFACT_ROOT}"
  export AUTOVLA_PUBLIC_DATA_ROOT="${PUBLIC_DATA_ROOT:-${MODEL_ROOT}}"
  export AUTOVLA_MODEL_ROOT="${MODEL_ROOT}"
  # shellcheck disable=SC1091
  source "${REPO}/scripts/env/activate_autovla_py312.sh"
fi

export PYTHONPATH="${REPO}:${REPO}/third_party/verl:${PYTHONPATH:-}"
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0,1,2,3,4,5,6,7,8,9,10,11,12,13,14,15}"
export TOKENIZERS_PARALLELISM=false
export TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD=true
# 关键: 不设 RAY_EXPERIMENTAL_NOSET_CUDA_VISIBLE_DEVICES(SFT TrainingWorker 主进程实例化, 设了 IndexError)
export VLLM_WORKER_MULTIPROC_METHOD="${VLLM_WORKER_MULTIPROC_METHOD:-spawn}"

# ---- 输入(标注产物) ----
ANN_JSONL="${ANN_JSONL:?set ANN_JSONL (from run_distill_twoturn_annotate.sh: .../01_annotated/annotated_distill_twoturn.jsonl)}"
test -s "${ANN_JSONL}"

# ---- student / 输出 ----
STUDENT_MODEL="${STUDENT_MODEL:-${MODEL_ROOT}/Qwen3-VL-8B-Instruct}"
test -d "${STUDENT_MODEL}"
RUN_TAG="${RUN_TAG:-distill_sft_$(date '+%Y%m%d_%H%M%S')}"
OUT_DIR="${OUT_DIR:-${ARTIFACT_ROOT}/${RUN_TAG}}"
mkdir -p "${OUT_DIR}"

# ---- SFT 超参(正式; 可覆盖) ----
NNODES="${NNODES:-1}"
NUM_GPUS="${NUM_GPUS:-16}"               # 全量 16 卡(8B FSDP seq16384 充裕)
TRAIN_BATCH_SIZE="${TRAIN_BATCH_SIZE:-16}"   # 必须 ≥ NUM_GPUS 且 ≤ 有效样本数
MICRO_BATCH_PER_GPU="${MICRO_BATCH_PER_GPU:-1}"
MAX_LENGTH="${MAX_LENGTH:-16384}"
MAX_TOKEN_LEN_PER_GPU="${MAX_TOKEN_LEN_PER_GPU:-16384}"
TOTAL_EPOCHS="${TOTAL_EPOCHS:-3}"
SAVE_FREQ="${SAVE_FREQ:-1}"
TEST_FREQ="${TEST_FREQ:-1}"
LR="${LR:-2e-5}"
SP_SIZE="${SP_SIZE:-1}"
FSDP_SIZE="${FSDP_SIZE:-${NUM_GPUS}}"
PROJECT_NAME="${PROJECT_NAME:-DistillMCQ-Qwen3VL-8B}"
EXPR_NAME="${EXPR_NAME:-DistillMCQ_qwen3vl8b_twoturn}"
SFT_MODULE="${SFT_MODULE:-verl.trainer.sft_trainer}"   # 4B 改 tools.verl_sft.run_sft_distill

echo "[distill-sft] REPO=${REPO} OUT=${OUT_DIR} student=${STUDENT_MODEL} module=${SFT_MODULE} gpus=${NUM_GPUS} epochs=${TOTAL_EPOCHS} ann=${ANN_JSONL}"

# ---------- 1) RL-annotated → VL-unified ----------
UNI_DIR="${OUT_DIR}/02_unified"; mkdir -p "${UNI_DIR}"
UNI_JSONL="${UNI_DIR}/sft_unified.jsonl"
python3 "${REPO}/tools/data_pipeline/rl_distill_to_sft_unified.py" \
  --input "${ANN_JSONL}" --output "${UNI_JSONL}"
test -s "${UNI_JSONL}"

# ---------- 2) VL-unified → verl SFT parquet ----------
PAR_DIR="${OUT_DIR}/03_parquet"; mkdir -p "${PAR_DIR}"
SFT_PARQUET="${PAR_DIR}/sft.parquet"
python3 "${REPO}/tools/data_pipeline/vl_unified_to_verl.py" \
  --input "${UNI_JSONL}" --output "${SFT_PARQUET}" \
  --target sft --serialize-cols --merge-system
test -s "${SFT_PARQUET}"

# ---------- 3) verl SFT(FSDP) ----------
CKPT_DIR="${OUT_DIR}/04_ckpt"
TENSORBOARD_DIR="${OUT_DIR}/05_tb"
mkdir -p "${CKPT_DIR}" "${TENSORBOARD_DIR}"
DISTILL_DS_PY="${REPO}/tools/verl_sft/distill_sft_dataset.py"

cd "${REPO}"
torchrun \
  --nnodes="${NNODES}" \
  --nproc_per_node="${NUM_GPUS}" \
  -m "${SFT_MODULE}" \
  data.train_files="['${SFT_PARQUET}']" \
  data.val_files="['${SFT_PARQUET}']" \
  data.train_batch_size="${TRAIN_BATCH_SIZE}" \
  data.micro_batch_size_per_gpu="${MICRO_BATCH_PER_GPU}" \
  data.max_token_len_per_gpu="${MAX_TOKEN_LEN_PER_GPU}" \
  data.max_length="${MAX_LENGTH}" \
  data.pad_mode=no_padding \
  data.truncation=right \
  data.use_dynamic_bsz=True \
  data.messages_key=messages \
  +data.image_key=images \
  +data.video_key=videos \
  data.ignore_input_ids_mismatch=True \
  +data.custom_cls.path="${DISTILL_DS_PY}" \
  +data.custom_cls.name=DistillSFTDataset \
  model.path="${STUDENT_MODEL}" \
  model.use_remove_padding=False \
  model.enable_gradient_checkpointing=True \
  model.trust_remote_code=True \
  engine=fsdp \
  optim=fsdp \
  optim.lr="${LR}" \
  optim.weight_decay=0.01 \
  optim.lr_warmup_steps_ratio=0.03 \
  optim.lr_scheduler_type=cosine \
  optim.clip_grad=1.0 \
  engine.ulysses_sequence_parallel_size="${SP_SIZE}" \
  engine.fsdp_size="${FSDP_SIZE}" \
  trainer.project_name="${PROJECT_NAME}" \
  trainer.experiment_name="${EXPR_NAME}" \
  trainer.default_local_dir="${CKPT_DIR}" \
  trainer.total_epochs="${TOTAL_EPOCHS}" \
  trainer.save_freq="${SAVE_FREQ}" \
  trainer.test_freq="${TEST_FREQ}" \
  trainer.logger='["console","tensorboard"]' \
  trainer.nnodes="${NNODES}" \
  trainer.n_gpus_per_node="${NUM_GPUS}" \
  trainer.resume_mode=auto \
  2>&1 | tee "${OUT_DIR}/sft_train.log"

echo "[distill-sft] DONE -> ${OUT_DIR}"
echo "  ckpt: ${CKPT_DIR}  tb: ${TENSORBOARD_DIR}  parquet: ${SFT_PARQUET}"
