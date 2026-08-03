#!/usr/bin/env bash
# worker 节点 join ray cluster(由 start_ray_head.sh 起的 head)。
#
# 用法(由 start_ray_head.sh 打印分发):
#   export PROJECT_ROOT=<含 envs/ 的 workspace>
#   RAY_HEAD_HOST=<head IP> bash scripts/multi_node/start_ray_worker.sh
#
# 本节点会注册其 16 卡到集群; verl rollout/FSDP actor 会被 ray 调度到这些节点。
# node_local routing(run_causal_mcq_rl_4node.sh 默认开)保证 rollout 只用本节点 vLLM
# server, 避免跨节点传 video tensor。
set -euo pipefail

REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
WORKSPACE="${PROJECT_ROOT:?set PROJECT_ROOT to the workspace dir that contains envs/}"
ENVS_ROOT="${ENVS_ROOT:-${WORKSPACE}/envs}"
RAY_BIN="${ENVS_ROOT}/autovla_overlay_py312/bin/ray"
[ -x "${RAY_BIN}" ] || { echo "ray CLI not found: ${RAY_BIN}" >&2; exit 1; }

RAY_HEAD_HOST="${RAY_HEAD_HOST:?set RAY_HEAD_HOST (head node IP, see start_ray_head.sh output)}"
RAY_PORT="${RAY_PORT:-6379}"
RAY_OBJECT_STORE_BYTES="${RAY_OBJECT_STORE_BYTES:-$((40 * 1024 * 1024 * 1024))}"

echo "[ray-worker] joining ${RAY_HEAD_HOST}:${RAY_PORT}"
"${RAY_BIN}" start \
  --address="${RAY_HEAD_HOST}:${RAY_PORT}" \
  --object-store-memory="${RAY_OBJECT_STORE_BYTES}"

echo "[ray-worker] joined. Verify on head: ray status"
