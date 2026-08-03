#!/usr/bin/env bash
# 在 head 节点起 ray cluster(多机多卡 RL 的前置; verl 用 ray, 非 torchrun)。
#
# 本脚本只起 ray head daemon; worker 节点另跑 start_ray_worker.sh join 后,
# 再由 run_causal_mcq_rl_4node.sh 设 RAY_ADDRESS 让 verl main_ppo 的 ray.init()
# 连上本集群(grpo 入口不设 ray_init.address, 默认读 RAY_ADDRESS 环境变量)。
#
# 仅需 ray CLI(在 autovla_overlay_py312 env 里), 不需要 verl/PYTHONPATH;
# 故只要求 PROJECT_ROOT(派生 ENVS_ROOT), 不要求 ARTIFACT_ROOT/MODEL_ROOT。
#
# 用法:
#   export PROJECT_ROOT=<含 envs/ 的 workspace>
#   bash scripts/multi_node/start_ray_head.sh
# 之后 stdout 会打印 worker join 命令(含 head IP), 分发到各 worker 节点执行。
set -euo pipefail

REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
WORKSPACE="${PROJECT_ROOT:?set PROJECT_ROOT to the workspace dir that contains envs/}"
ENVS_ROOT="${ENVS_ROOT:-${WORKSPACE}/envs}"
RAY_BIN="${ENVS_ROOT}/autovla_overlay_py312/bin/ray"
[ -x "${RAY_BIN}" ] || { echo "ray CLI not found: ${RAY_BIN}" >&2; exit 1; }

RAY_PORT="${RAY_PORT:-6379}"
RAY_DASHBOARD_PORT="${RAY_DASHBOARD_PORT:-8265}"
RAY_DASHBOARD_HOST="${RAY_DASHBOARD_HOST:-0.0.0.0}"
# object store 默认 40GB(每节点); 多卡 rollout video tensor 较大, 太小会 spill 到磁盘
RAY_OBJECT_STORE_BYTES="${RAY_OBJECT_STORE_BYTES:-$((40 * 1024 * 1024 * 1024))}"
RAY_MIN_NUM_WORKERS="${RAY_MIN_WORKERS:-1}"   # head 自身算 1 个, 加上各 worker

HEAD_IP="${RAY_HEAD_IP:-$(hostname -I | awk '{print $1}')}"

echo "[ray-head] starting on ${HEAD_IP}:${RAY_PORT} (dashboard ${RAY_DASHBOARD_PORT})"
"${RAY_BIN}" start --head \
  --port="${RAY_PORT}" \
  --dashboard-port="${RAY_DASHBOARD_PORT}" \
  --dashboard-host="${RAY_DASHBOARD_HOST}" \
  --object-store-memory="${RAY_OBJECT_STORE_BYTES}" \
  --min-num-workers="${RAY_MIN_NUM_WORKERS}"

echo
echo "========================================================================"
echo "Ray head is up. On each worker node run:"
echo "  export PROJECT_ROOT=<含 envs/ 的 workspace>"
echo "  RAY_HEAD_HOST=${HEAD_IP} bash ${REPO}/scripts/multi_node/start_ray_worker.sh"
echo
echo "Then on the head node run the 4-node RL entry:"
echo "  RAY_HEAD_HOST=${HEAD_IP} bash ${REPO}/scripts/multi_node/run_causal_mcq_rl_4node.sh"
echo "========================================================================"
