#!/usr/bin/env bash
# Activate the Waymo TFRecord py3.9 env. Only needed for stage-01 Waymo
# TFRecord decoding / image-bytes extraction in the data pipeline.
#
#   ENVS_ROOT                dir holding the conda envs
#   AUTOVLA_PUBLIC_DATA_ROOT read-only public vision dataset root
set -euo pipefail

export REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
export AUTOVLA_REPO="${REPO_ROOT}"

: "${ENVS_ROOT:?Set ENVS_ROOT to the dir holding your conda envs (see README).}"
: "${AUTOVLA_PUBLIC_DATA_ROOT:?Set AUTOVLA_PUBLIC_DATA_ROOT (public vision data).}"

source "${ENVS_ROOT}/autovla_waymo_py39/bin/activate"
export PYTHONPATH="${REPO_ROOT}:${PYTHONPATH:-}"
cd "${REPO_ROOT}"
