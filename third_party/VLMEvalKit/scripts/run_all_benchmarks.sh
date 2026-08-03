#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
REPO_ROOT=$(cd "${SCRIPT_DIR}/.." && pwd)
EVAL_SCRIPT="${EVAL_SCRIPT:-${SCRIPT_DIR}/eval_qwen3_vl_2b_via_local_vllm.sh}"

JOBS="${JOBS:-1}"
LOG_DIR="${LOG_DIR:-${REPO_ROOT}/logs/run_all_benchmarks_$(date +%Y%m%d_%H%M%S)}"

declare -a TASK_DATASETS=()
declare -a TASK_COMMANDS=()
declare -a FAILED_DATASETS=()
declare -A PID_TO_DATASET=()
declare -A PID_TO_LOG=()

timestamp() {
    date '+%F %T'
}

die() {
    echo "Error: $*" >&2
    exit 1
}

usage() {
    cat <<EOF
Usage: $(basename "$0") [options]

Options:
  -j, --jobs N       Maximum number of concurrent benchmarks (default: JOBS env or 1)
  -l, --log-dir DIR  Directory for per-dataset logs
  -h, --help         Show this help message

Environment overrides:
  EVAL_SCRIPT        Evaluation script path
  JOBS               Same as --jobs
  LOG_DIR            Same as --log-dir
EOF
}

parse_args() {
    while [[ $# -gt 0 ]]; do
        case "$1" in
            -j|--jobs)
                [[ $# -ge 2 ]] || die "Missing value for $1"
                JOBS="$2"
                shift 2
                ;;
            --jobs=*)
                JOBS="${1#*=}"
                shift
                ;;
            -l|--log-dir)
                [[ $# -ge 2 ]] || die "Missing value for $1"
                LOG_DIR="$2"
                shift 2
                ;;
            --log-dir=*)
                LOG_DIR="${1#*=}"
                shift
                ;;
            -h|--help)
                usage
                exit 0
                ;;
            *)
                die "Unknown argument: $1"
                ;;
        esac
    done

    [[ "$JOBS" =~ ^[1-9][0-9]*$ ]] || die "--jobs must be a positive integer, got: ${JOBS}"
}

sanitize_name() {
    local name="$1"
    name="${name// /_}"
    name="${name//\//_}"
    name="${name//:/_}"
    printf '%s' "$name"
}

add_task() {
    local dataset="$1"
    local cmd="$2"
    TASK_DATASETS+=("${dataset}")
    TASK_COMMANDS+=("${cmd}")
}

build_tasks() {
    add_task "CV-Bench-3D" \
        "DATASET=CV-Bench-3D bash ${EVAL_SCRIPT}"
    add_task "CV-Bench-2D" \
        "DATASET=CV-Bench-2D bash ${EVAL_SCRIPT}"
    add_task "DA-2K" \
        "DA2K_ROOT=/data/benchmarks/DA-2K/DA-2K DATASET=DA-2K LOCAL_MEDIA=0 bash ${EVAL_SCRIPT}"
    add_task "ERQA" \
        "DATASET=ERQA bash ${EVAL_SCRIPT}"
    add_task "EmbSpatialBench" \
        "DATASET=EmbSpatialBench bash ${EVAL_SCRIPT}"
    add_task "RoboSpatialHome" \
        "DATASET=RoboSpatialHome bash ${EVAL_SCRIPT}"
    add_task "MMSIBench_wo_circular" \
        "DATASET=MMSIBench_wo_circular bash ${EVAL_SCRIPT}"
    add_task "RefSpatial-Bench-Location" \
        "REFSPATIAL_ROOT=/data/benchmarks/RefSpatial-Bench DATASET=RefSpatial-Bench-Location LOCAL_MEDIA=0 bash ${EVAL_SCRIPT}"
    add_task "RefSpatial-Bench-Placement" \
        "REFSPATIAL_ROOT=/data/benchmarks/RefSpatial-Bench DATASET=RefSpatial-Bench-Placement LOCAL_MEDIA=0 bash ${EVAL_SCRIPT}"
    add_task "RefSpatial-Bench-Unseen" \
        "REFSPATIAL_ROOT=/data/benchmarks/RefSpatial-Bench DATASET=RefSpatial-Bench-Unseen LOCAL_MEDIA=0 bash ${EVAL_SCRIPT}"
    add_task "3DSRBench" \
        "DATASET=3DSRBench bash ${EVAL_SCRIPT}"
    add_task "ViewSpatialBench" \
        "VIEWSPATIAL_ROOT=/data/benchmarks/ViewSpatial-Bench DATASET=ViewSpatialBench LOCAL_MEDIA=0 bash ${EVAL_SCRIPT}"
    # add_task "VSI-Bench_16frame" \
    #     "VSIBENCH_ROOT=/data/benchmarks/VSI-Bench DATASET=VSI-Bench_16frame LOCAL_MEDIA=0 bash ${EVAL_SCRIPT}"
    # add_task "VSI-Bench_32frame" \
    #     "VSIBENCH_ROOT=/data/benchmarks/VSI-Bench DATASET=VSI-Bench_32frame LOCAL_MEDIA=0 bash ${EVAL_SCRIPT}"
    # add_task "VSI-Bench_64frame" \
    #     "VSIBENCH_ROOT=/data/benchmarks/VSI-Bench DATASET=VSI-Bench_64frame LOCAL_MEDIA=0 bash ${EVAL_SCRIPT}"
    # add_task "VSI-Bench_128frame" \
    #     "VSIBENCH_ROOT=/data/benchmarks/VSI-Bench DATASET=VSI-Bench_128frame LOCAL_MEDIA=0 bash ${EVAL_SCRIPT}"
    # add_task "VSI-Bench_1fps" \
    #     "VSIBENCH_ROOT=/data/benchmarks/VSI-Bench DATASET=VSI-Bench_1fps LOCAL_MEDIA=0 bash ${EVAL_SCRIPT}"
    # add_task "VSI-Bench_2fps" \
    #     "VSIBENCH_ROOT=/data/benchmarks/VSI-Bench DATASET=VSI-Bench_2fps LOCAL_MEDIA=0 bash ${EVAL_SCRIPT}"
}

stop_running_jobs() {
    local pid
    for pid in "${!PID_TO_DATASET[@]}"; do
        kill "${pid}" 2>/dev/null || true
    done
}

handle_interrupt() {
    echo
    echo "[$(timestamp)] Interrupted, stopping running benchmarks..." >&2
    stop_running_jobs
    wait || true
    exit 130
}

launch_task() {
    local idx="$1"
    local dataset="${TASK_DATASETS[$idx]}"
    local cmd="${TASK_COMMANDS[$idx]}"
    local safe_name
    local log_file
    local pid

    safe_name="$(sanitize_name "${dataset}")"
    printf -v log_file '%s/%02d_%s.log' "${LOG_DIR}" "$((idx + 1))" "${safe_name}"

    echo "[$(timestamp)] START ${dataset} -> ${log_file}"

    (
        echo "[$(timestamp)] START ${dataset}"
        echo "[$(timestamp)] CMD   ${cmd}"
        eval "${cmd}"
    ) >"${log_file}" 2>&1 &
    pid=$!

    PID_TO_DATASET["$pid"]="${dataset}"
    PID_TO_LOG["$pid"]="${log_file}"
}

reap_one() {
    local finished_pid=""
    local exit_code=0
    local dataset
    local log_file

    if wait -n -p finished_pid; then
        exit_code=0
    else
        exit_code=$?
    fi

    dataset="${PID_TO_DATASET[$finished_pid]:-unknown}"
    log_file="${PID_TO_LOG[$finished_pid]:-unknown}"
    unset "PID_TO_DATASET[$finished_pid]" "PID_TO_LOG[$finished_pid]"

    if [[ "${exit_code}" -eq 0 ]]; then
        echo "[$(timestamp)] OK   ${dataset}"
    else
        echo "[$(timestamp)] FAIL ${dataset} (exit ${exit_code}), see ${log_file}" >&2
        FAILED_DATASETS+=("${dataset}")
    fi
}

main() {
    parse_args "$@"

    [[ -f "${EVAL_SCRIPT}" ]] || die "Eval script not found: ${EVAL_SCRIPT}"

    mkdir -p "${LOG_DIR}"
    build_tasks

    local total="${#TASK_DATASETS[@]}"
    local idx
    local failed_count

    [[ "${total}" -gt 0 ]] || die "No benchmark tasks configured"

    trap handle_interrupt INT TERM

    echo "[$(timestamp)] Running ${total} benchmarks with jobs=${JOBS}"
    echo "[$(timestamp)] Logs will be written to ${LOG_DIR}"

    for idx in "${!TASK_DATASETS[@]}"; do
        while [[ "${#PID_TO_DATASET[@]}" -ge "${JOBS}" ]]; do
            reap_one
        done
        launch_task "${idx}"
    done

    while [[ "${#PID_TO_DATASET[@]}" -gt 0 ]]; do
        reap_one
    done

    failed_count="${#FAILED_DATASETS[@]}"
    if [[ "${failed_count}" -gt 0 ]]; then
        local dataset
        echo
        echo "[$(timestamp)] Failed benchmarks (${failed_count}/${total}):" >&2
        for dataset in "${FAILED_DATASETS[@]}"; do
            echo "  - ${dataset}" >&2
        done
        return 1
    fi

    echo
    echo "[$(timestamp)] All ${total} benchmarks finished successfully."
}

main "$@"
