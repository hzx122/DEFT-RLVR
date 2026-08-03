#!/usr/bin/env bash
# Activate the main DEFT-RLVR python env (py3.12 overlay) used for data
# pipeline, cold-start SFT, conversion, and rubric-judge RL.
#
# External roots the user must export before running any chain script:
#   ENVS_ROOT                 dir holding the conda envs (e.g. /path/to/envs)
#   AUTOVLA_ARTIFACT_ROOT     writable output / checkpoint dir
#   AUTOVLA_PUBLIC_DATA_ROOT  read-only public vision dataset root
#   AUTOVLA_MODEL_ROOT        pretrained VLA model root
set -euo pipefail

export REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
export AUTOVLA_REPO="${REPO_ROOT}"

: "${ENVS_ROOT:?Set ENVS_ROOT to the dir holding your conda envs (see README).}"
: "${AUTOVLA_ARTIFACT_ROOT:?Set AUTOVLA_ARTIFACT_ROOT (writable output dir).}"
: "${AUTOVLA_PUBLIC_DATA_ROOT:?Set AUTOVLA_PUBLIC_DATA_ROOT (public vision data).}"
: "${AUTOVLA_MODEL_ROOT:?Set AUTOVLA_MODEL_ROOT (pretrained model dir).}"

source "${ENVS_ROOT}/autovla_overlay_py312/bin/activate"
export PYTHONPATH="${REPO_ROOT}:${PYTHONPATH:-}"
cd "${REPO_ROOT}"
