#!/usr/bin/env bash
# 1 节点端到端 distill SFT smoke(当前镜像 env)。
# 链路: 起 397B teacher → 两轮标注(annotate_distill_twoturn_local) →
#       RL→VL-unified(rl_distill_to_sft_unified) → vl_unified_to_verl sft parquet →
#       torchrun verl.trainer.sft_trainer(8B FSDP, 1ep) → checkpoint + TB。
# 不 source 内部 env, 不改既有 verl_sft_distill_entry.sh(自带镜像-env torchrun 段)。
# 复用既有 tools/verl_sft/distill_sft_dataset.py(custom_cls, 不改); 8B 用 verl 原生 sft_trainer。
set -euo pipefail

REPO_ROOT="${REPO_ROOT:-$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)}"
DATA_ROOT="${DATA_ROOT:-$(dirname "${REPO_ROOT}")/DEFT-RLVR-data/data}"
SMOKE_INPUT="${SMOKE_INPUT:-${DATA_ROOT}/causal_mcq_rl_smoke20_frames_rubrics.jsonl}"
ARTIFACT_ROOT="${ARTIFACT_ROOT:-${AUTOVLA_ARTIFACT_ROOT:-${REPO_ROOT}/outputs}}"
RUN_TAG="${RUN_TAG:-distill_sft_smoke_$(date '+%Y%m%d_%H%M%S')}"
OUT_DIR="${OUT_DIR:-${ARTIFACT_ROOT}/${RUN_TAG}}"

# ---- teacher / student ----
MODEL_ROOT="${MODEL_ROOT:-${AUTOVLA_MODEL_ROOT:-/data/models}}"
TEACHER_MODEL_PATH="${TEACHER_MODEL_PATH:-${MODEL_ROOT}/Qwen3.5-397B-A17B}"
STUDENT_MODEL="${STUDENT_MODEL:-${MODEL_ROOT}/Qwen3-VL-8B-Instruct}"
TEACHER_QUANT="${TEACHER_QUANT:-full}"   # full | int4(full OOM 时改 int4)

# ---- annotate ----
ANN_NUM_SHARDS="${ANN_NUM_SHARDS:-4}"           # 并发标注分片(打满单 teacher 副本)
ANN_LIMIT="${ANN_LIMIT:-4}"                      # 每分片最多标注 N 条(× shards ≥ train_batch_size)
ANN_MAX_TOKENS="${ANN_MAX_TOKENS:-12000}"        # 397B thinking, 单段 ~8.5–10.8k, 8192 会截断
ANN_REQUEST_TIMEOUT="${ANN_REQUEST_TIMEOUT:-1800}"
ANN_TEMPERATURE="${ANN_TEMPERATURE:-1.0}"
ANN_TOP_P="${ANN_TOP_P:-0.95}"

# ---- SFT 超参(smoke, 可覆盖) ----
NNODES=1
# smoke 默认 8 卡(8B FSDP 在 8×96GB 上 seq16384 绰绰有余; 且 train_batch_size 必须
# ≤ 有效样本数又 ≥ world_size, smoke20 去掉缺 mp4 的约 13-16 有效条, 8 卡/batch8 稳)。
# 全量跑可覆盖 NUM_GPUS=16 TRAIN_BATCH_SIZE=16 并保证 ≥16 有效样本。
NUM_GPUS="${NUM_GPUS:-8}"
TRAIN_BATCH_SIZE="${TRAIN_BATCH_SIZE:-8}"       # 必须 ≥ NUM_GPUS 且 ≤ 有效样本数
MICRO_BATCH_PER_GPU="${MICRO_BATCH_PER_GPU:-1}"
MAX_LENGTH="${MAX_LENGTH:-16384}"
MAX_TOKEN_LEN_PER_GPU="${MAX_TOKEN_LEN_PER_GPU:-16384}"
TOTAL_EPOCHS="${TOTAL_EPOCHS:-1}"
SAVE_FREQ="${SAVE_FREQ:-1}"
TEST_FREQ="${TEST_FREQ:-1}"
LR="${LR:-2e-5}"
SP_SIZE="${SP_SIZE:-1}"
FSDP_SIZE="${FSDP_SIZE:-${NUM_GPUS}}"
PROJECT_NAME="${PROJECT_NAME:-DistillMCQ-Qwen3VL-8B}"
EXPR_NAME="${EXPR_NAME:-DistillMCQ_qwen3vl8b_twoturn_smoke}"
# SFT 入口模块: 8B(qwen3_vl) 用 verl 原生 sft_trainer(verl 自带 get_qwen3_vl_rope_index 正确,
#   不需 run_sft_distill 的 qwen3.5 rope monkeypatch — 那个对 8B 有害)。
# 换学生为 Qwen3.5-4B 时改 SFT_MODULE=tools.verl_sft.run_sft_distill(启用 qwen3.5 rope 修正)。
SFT_MODULE="${SFT_MODULE:-verl.trainer.sft_trainer}"

# ---- env(镜像 /usr/local python) ----
export PYTHONPATH="${REPO_ROOT}:${REPO_ROOT}/third_party/verl:${PYTHONPATH:-}"
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0,1,2,3,4,5,6,7,8,9,10,11,12,13,14,15}"
export TOKENIZERS_PARALLELISM=false
export TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD=true
# 关键: 不设 RAY_EXPERIMENTAL_NOSET_CUDA_VISIBLE_DEVICES(SFT TrainingWorker 在主进程实例化,
# 设了会 get_accelerator_ids() 空 → IndexError; 见既有 verl_sft_distill_entry 注释)
export VLLM_WORKER_MULTIPROC_METHOD="${VLLM_WORKER_MULTIPROC_METHOD:-spawn}"

TEACHER_LOG_DIR="${OUT_DIR}/teacher_logs"
mkdir -p "${OUT_DIR}" "${TEACHER_LOG_DIR}"

echo "[smoke] REPO=${REPO_ROOT} OUT=${OUT_DIR} teacher=${TEACHER_QUANT} student=${STUDENT_MODEL} sft_module=${SFT_MODULE}"
test -s "${SMOKE_INPUT}"
test -d "${STUDENT_MODEL}"
test -d "${TEACHER_MODEL_PATH}"

# ---------- 1) 起 397B teacher(镜像 env) ----------
TEACHER_QUANT="${TEACHER_QUANT}" MODEL_PATH="${TEACHER_MODEL_PATH}" \
LOG_DIR="${TEACHER_LOG_DIR}" \
GPUS="${CUDA_VISIBLE_DEVICES}" PORT=8035 \
bash "${REPO_ROOT}/scripts/local/serve_qwen35_397b_teacher.sh"
# trap: 退出时停 teacher
TEACHER_PID_FILE="${TEACHER_LOG_DIR}/teacher.pid"
trap 'if [ -f "${TEACHER_PID_FILE}" ]; then kill -TERM -"$(cat ${TEACHER_PID_FILE})" 2>/dev/null || true; echo "[smoke] teacher stopped"; fi' EXIT

set +u; source "${TEACHER_LOG_DIR}/teacher_endpoint.env"; set -u

# ---------- 2) 两轮 teacher 标注(并发分片) ----------
ANN_DIR="${OUT_DIR}/01_annotated"; mkdir -p "${ANN_DIR}"
pids=()
for ((s=0; s<ANN_NUM_SHARDS; s++)); do
  python3 "${REPO_ROOT}/tools/cot_annotation/annotate_distill_twoturn_local.py" \
    --input "${SMOKE_INPUT}" \
    --output-dir "${ANN_DIR}" \
    --base-url "${COT_BASE_URL}" --model "${COT_MODEL}" --api-key "${LOCAL_VLLM_TEACHER_API_KEY}" \
    --limit "${ANN_LIMIT}" --num-shards "${ANN_NUM_SHARDS}" --shard-index "${s}" \
    --max-tokens "${ANN_MAX_TOKENS}" --temperature "${ANN_TEMPERATURE}" --top-p "${ANN_TOP_P}" \
    --request-timeout "${ANN_REQUEST_TIMEOUT}" --retries 2 \
    --resume \
    > "${ANN_DIR}/shard_${s}.log" 2>&1 &
  pids+=($!)
done
echo "[smoke] launched ${#pids[@]} annotate shards"
fail=0
for pid in "${pids[@]}"; do wait "${pid}" || fail=1; done
[ "${fail}" -eq 0 ] || { echo "[smoke] some annotate shard failed"; exit 1; }
# 合并各分片产物
ANN_JSONL="${ANN_DIR}/annotated_distill_twoturn.jsonl"
cat "${ANN_DIR}"/annotated_distill_twoturn_shard*.jsonl 2>/dev/null > "${ANN_JSONL}" || \
  cat "${ANN_DIR}"/annotated_distill_twoturn.jsonl 2>/dev/null > "${ANN_JSONL}" || true
test -s "${ANN_JSONL}"
N_ANN="$(wc -l < "${ANN_JSONL}")"
echo "[smoke] annotated samples: ${N_ANN}"

# ---------- 2.5) 停 teacher 释放 GPU(关键! 单节点同 GPU 装不下 397B teacher + 8B SFT) ----------
#   标注已完成, 后续 parquet 转换 / SFT 都不需要 teacher。若不先停, SFT torchrun 会与
#   teacher 抢 GPU(teacher 占 ~88GB/卡) -> CUDA OOM。trap 仅在脚本退出时杀, 此时已晚。
if [ -f "${TEACHER_PID_FILE}" ]; then
  kill -TERM -"$(cat "${TEACHER_PID_FILE}")" 2>/dev/null || true
  sleep 10
  pkill -9 -f "vllm serve.*Qwen3.5-397B" 2>/dev/null || true
  sleep 5
  echo "[smoke] teacher stopped (GPU freed for SFT)"
fi

# ---------- 3) RL → VL-unified SFT ----------
UNI_DIR="${OUT_DIR}/02_unified"; mkdir -p "${UNI_DIR}"
UNI_JSONL="${UNI_DIR}/sft_unified.jsonl"
python3 "${REPO_ROOT}/tools/data_pipeline/rl_distill_to_sft_unified.py" \
  --input "${ANN_JSONL}" --output "${UNI_JSONL}"
test -s "${UNI_JSONL}"

# ---------- 4) VL-unified → verl SFT parquet ----------
PAR_DIR="${OUT_DIR}/03_parquet"; mkdir -p "${PAR_DIR}"
SFT_PARQUET="${PAR_DIR}/sft.parquet"
python3 "${REPO_ROOT}/tools/data_pipeline/vl_unified_to_verl.py" \
  --input "${UNI_JSONL}" --output "${SFT_PARQUET}" \
  --target sft --serialize-cols --merge-system
test -s "${SFT_PARQUET}"

# ---------- 5) verl SFT(FSDP, 8B, 1ep) ----------
CKPT_DIR="${OUT_DIR}/04_ckpt"
TENSORBOARD_DIR="${OUT_DIR}/05_tb"
mkdir -p "${CKPT_DIR}" "${TENSORBOARD_DIR}"
DISTILL_DS_PY="${REPO_ROOT}/tools/verl_sft/distill_sft_dataset.py"

cd "${REPO_ROOT}"
torchrun \
  --nnodes=${NNODES} \
  --nproc_per_node=${NUM_GPUS} \
  -m ${SFT_MODULE} \
  data.train_files="['${SFT_PARQUET}']" \
  data.val_files="['${SFT_PARQUET}']" \
  data.train_batch_size=${TRAIN_BATCH_SIZE} \
  data.micro_batch_size_per_gpu=${MICRO_BATCH_PER_GPU} \
  data.max_token_len_per_gpu=${MAX_TOKEN_LEN_PER_GPU} \
  data.max_length=${MAX_LENGTH} \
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
  optim.lr=${LR} \
  optim.weight_decay=0.01 \
  optim.lr_warmup_steps_ratio=0.03 \
  optim.lr_scheduler_type=cosine \
  optim.clip_grad=1.0 \
  engine.ulysses_sequence_parallel_size=${SP_SIZE} \
  engine.fsdp_size=${FSDP_SIZE} \
  trainer.project_name="${PROJECT_NAME}" \
  trainer.experiment_name="${EXPR_NAME}" \
  trainer.default_local_dir="${CKPT_DIR}" \
  trainer.total_epochs=${TOTAL_EPOCHS} \
  trainer.save_freq=${SAVE_FREQ} \
  trainer.test_freq=${TEST_FREQ} \
  trainer.logger='["console","tensorboard"]' \
  trainer.nnodes=${NNODES} \
  trainer.n_gpus_per_node=${NUM_GPUS} \
  trainer.resume_mode=auto \
  2>&1 | tee "${OUT_DIR}/sft_train.log"

echo "[smoke] DONE -> ${OUT_DIR}"
echo "[smoke] ckpt: ${CKPT_DIR}  tb: ${TENSORBOARD_DIR}  parquet: ${SFT_PARQUET}"
