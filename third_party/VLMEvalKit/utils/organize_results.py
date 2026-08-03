#!/usr/bin/env python3
"""
整理 VLMEvalKit 评估结果
- 收集 outputs/ 和 logs/ 到目标目录
- 从 outputs/vllm_default/T*/ 提取 case 到 cases/<benchmark>.jsonl
- 从预测文件和评分文件提取统一格式 case 到 cases_unified/<benchmark>.jsonl
- 汇总指标到 overall.json（极简）和 metrics.json（详细）
"""
import json
import shutil
import sys
from pathlib import Path
import pandas as pd

from unified_case_utils import (
    UNIFIED_CASES_DIR,
    dataframe_to_unified_cases,
    is_present,
    load_prediction_dataframe,
    merge_unified_dataframes,
)

# 各 benchmark 的展示顺序和对应的 primary metric key
BENCHMARK_ORDER = [
    "CV-Bench-2D",
    "CV-Bench-3D",
    "DA-2K",
    "ERQA",
    "EmbSpatialBench",
    "RoboSpatialHome",
    "3DSRBench",
    "MMSIBench_wo_circular",
    "RefSpatial-Bench-Location",
    "RefSpatial-Bench-Placement",
    "RefSpatial-Bench-Unseen",
    "ViewSpatialBench",
]

PRIMARY_METRIC_KEY = {
    "CV-Bench-2D": "split=2D|Overall",
    "CV-Bench-3D": "split=3D|Overall",
    "DA-2K": "overall",
    "ERQA": "overall",
    "EmbSpatialBench": "overall",
    "RoboSpatialHome": "accuracy",
    "3DSRBench": "setting=circ_eval|Overall",
    "MMSIBench_wo_circular": "overall",
    "RefSpatial-Bench-Location": "Split=Overall|Success Rate (%)",
    "RefSpatial-Bench-Placement": "Split=Overall|Success Rate (%)",
    "RefSpatial-Bench-Unseen": "Split=Overall|Success Rate (%)",
    "ViewSpatialBench": "overall",
}

# Benchmarks that report metrics in 0~1 range and need to be scaled to 0~100 for overall.json
SCALE_TO_100 = {
    "CV-Bench-2D",
    "CV-Bench-3D",
    "DA-2K",
    "3DSRBench",
}


# 每个 benchmark 的 case 来源必须显式指定，避免通用后缀检索选错文件。
# 值可以是单个文件模板，也可以是多个文件模板；多个文件会按 index 合并。
CASE_SOURCE_FILES = {
    "3DSRBench": ["{model}_{benchmark}_result.xlsx"],
    "CV-Bench-2D": ["{model}_{benchmark}_exact_matching_result.xlsx"],
    "CV-Bench-3D": ["{model}_{benchmark}_exact_matching_result.xlsx"],
    "DA-2K": ["{model}_{benchmark}_score.xlsx"],
    "ERQA": ["{model}_{benchmark}_extract_matching.xlsx"],
    "EmbSpatialBench": ["{model}_{benchmark}_extract_matching.xlsx"],
    "MMSIBench_wo_circular": ["{model}_{benchmark}_extract_matching.xlsx"],
    "RoboSpatialHome": ["{model}_{benchmark}_Point2D.xlsx"],
    "ViewSpatialBench": ["{model}_{benchmark}_extract_matching.xlsx"],
    "RefSpatial-Bench-Location": [
        "{model}_{benchmark}.xlsx",
        "{model}_{benchmark}_detail.xlsx",
    ],
    "RefSpatial-Bench-Placement": [
        "{model}_{benchmark}.xlsx",
        "{model}_{benchmark}_detail.xlsx",
    ],
    "RefSpatial-Bench-Unseen": [
        "{model}_{benchmark}.xlsx",
        "{model}_{benchmark}_detail.xlsx",
    ],
}


def read_xlsx(xlsx_path):
    """读取 xlsx 为 DataFrame。"""
    try:
        return pd.read_excel(xlsx_path)
    except Exception as e:
        print(f"Warning: Failed to read {xlsx_path}: {e}", file=sys.stderr)
        return None


def dataframe_to_cases(df):
    """从 DataFrame 提取 case 列表。"""
    if df is None:
        return []

    cases = []
    for _, row in df.iterrows():
        case = row.to_dict()
        case = {k: (None if pd.isna(v) else v) for k, v in case.items()}
        cases.append(case)

    return cases


def merge_case_dataframes(dataframes, benchmark_name):
    """按 index 合并同一 benchmark 的多个固定 case 源。"""
    if not dataframes:
        return None
    if len(dataframes) == 1:
        return dataframes[0]

    base = dataframes[0]
    for extra in dataframes[1:]:
        join_cols = [col for col in ("index",) if col in base.columns and col in extra.columns]
        if not join_cols:
            print(
                f"Warning: Cannot merge case sources for {benchmark_name}: no common index column",
                file=sys.stderr,
            )
            continue

        # 保留补充表中新增的评测字段，避免重复列覆盖原始输入字段。
        extra_cols = join_cols + [
            col for col in extra.columns
            if col not in base.columns and col not in join_cols
        ]
        base = base.merge(extra[extra_cols], on=join_cols, how="left")

    return base


def load_case_dataframe(t_dir, benchmark_name):
    """按 benchmark 的固定配置读取 case 源文件。"""
    model_prefix = t_dir.parent.name  # vllm_default
    templates = CASE_SOURCE_FILES.get(benchmark_name)
    if templates is None:
        print(
            f"Warning: No hardcoded case source configured for {benchmark_name}",
            file=sys.stderr,
        )
        return None

    dataframes = []
    missing = []
    for template in templates:
        filename = template.format(model=model_prefix, benchmark=benchmark_name)
        xlsx_path = t_dir / filename
        if not xlsx_path.exists():
            missing.append(filename)
            continue

        df = read_xlsx(xlsx_path)
        if df is not None:
            dataframes.append(df)

    if missing:
        print(
            f"Warning: Missing case source(s) for {benchmark_name}: {', '.join(missing)}",
            file=sys.stderr,
        )

    return merge_case_dataframes(dataframes, benchmark_name)


def organize_results(source_dir, result_dir):
    """
    收集并整理评估结果

    Args:
        source_dir: VLMEvalKit 工作目录（含 outputs/ 和 logs/）
        result_dir: 最终输出目录
    """
    source_dir = Path(source_dir)
    result_dir = Path(result_dir)
    result_dir.mkdir(parents=True, exist_ok=True)

    # 收集产物
    for subdir in ("outputs", "logs"):
        src = source_dir / subdir
        dst = result_dir / subdir
        if src.exists():
            if dst.exists():
                shutil.rmtree(dst)
            shutil.copytree(src, dst)
            print(f"Copied {src} -> {dst}")

    # 扫描所有 T* 目录
    vllm_dir = result_dir / "outputs" / "vllm_default"
    if not vllm_dir.exists():
        print(f"Error: {vllm_dir} not found", file=sys.stderr)
        return

    t_dirs = sorted(vllm_dir.glob("T*"))
    if not t_dirs:
        print(f"Warning: No T* directories found in {vllm_dir}", file=sys.stderr)
        return

    detailed = {
        "experiment_name": result_dir.name,
        "result_dir": str(result_dir),
        "benchmarks": {},
        "summary": {}
    }

    benchmark_cases = {}
    benchmark_unified_cases = {}

    for t_dir in t_dirs:
        status_file = t_dir / "status.json"
        if not status_file.exists():
            continue

        with open(status_file) as f:
            status = json.load(f)

        for dataset_name, dataset_info in status.get("datasets", {}).items():
            if dataset_info.get("status") != "done":
                continue

            if dataset_name not in detailed["benchmarks"]:
                # 使用写死的 primary_metric，fallback 到 status.json 中的值
                primary_key = PRIMARY_METRIC_KEY.get(
                    dataset_name, dataset_info.get("primary_metric")
                )
                detailed["benchmarks"][dataset_name] = {
                    "eval_id": status["eval_id"],
                    "created_at": status.get("created_at"),
                    "judge_model": dataset_info.get("judge_model"),
                    "primary_metric": primary_key,
                    "metrics": dataset_info.get("metrics", {})
                }

            case_df = load_case_dataframe(t_dir, dataset_name)
            if case_df is not None:
                cases = dataframe_to_cases(case_df)
                if cases:
                    if dataset_name not in benchmark_cases:
                        benchmark_cases[dataset_name] = []
                    benchmark_cases[dataset_name].extend(cases)
                    print(f"Extracted {len(cases)} cases from {dataset_name}")

            prediction_df = load_prediction_dataframe(t_dir, dataset_name, read_xlsx)
            unified_df = merge_unified_dataframes(prediction_df, case_df, dataset_name)
            unified_cases = dataframe_to_unified_cases(unified_df)
            if unified_cases:
                if dataset_name not in benchmark_unified_cases:
                    benchmark_unified_cases[dataset_name] = []
                benchmark_unified_cases[dataset_name].extend(unified_cases)
                missing_prompt_count = sum(
                    1 for case in unified_cases
                    if not is_present(case.get("prompt"))
                )
                if missing_prompt_count:
                    print(
                        f"Warning: {dataset_name} has {missing_prompt_count} unified cases without prompt",
                        file=sys.stderr,
                    )
                print(f"Extracted {len(unified_cases)} unified cases from {dataset_name}")

    # 写入 cases/*.jsonl
    cases_dir = result_dir / "cases"
    cases_dir.mkdir(parents=True, exist_ok=True)
    for benchmark_name, cases in benchmark_cases.items():
        jsonl_path = cases_dir / f"{benchmark_name}.jsonl"
        with open(jsonl_path, "w", encoding="utf-8") as f:
            for case in cases:
                f.write(json.dumps(case, ensure_ascii=False) + "\n")
        print(f"Wrote {len(cases)} cases to {jsonl_path}")

    # 写入 cases_unified/*.jsonl
    unified_cases_dir = result_dir / UNIFIED_CASES_DIR
    unified_cases_dir.mkdir(parents=True, exist_ok=True)
    for benchmark_name, cases in benchmark_unified_cases.items():
        jsonl_path = unified_cases_dir / f"{benchmark_name}.jsonl"
        with open(jsonl_path, "w", encoding="utf-8") as f:
            for case in cases:
                f.write(json.dumps(case, ensure_ascii=False) + "\n")
        print(f"Wrote {len(cases)} unified cases to {jsonl_path}")

    # 按定义顺序提取主指标
    primary_metrics = {}
    # 先按 BENCHMARK_ORDER 顺序
    for bench_name in BENCHMARK_ORDER:
        if bench_name in detailed["benchmarks"]:
            info = detailed["benchmarks"][bench_name]
            primary_key = info.get("primary_metric")
            if primary_key and primary_key in info["metrics"]:
                primary_metrics[bench_name] = info["metrics"][primary_key]
    # 再追加不在 ORDER 中的 benchmark
    for bench_name, info in detailed["benchmarks"].items():
        if bench_name not in primary_metrics:
            primary_key = info.get("primary_metric")
            if primary_key and primary_key in info["metrics"]:
                primary_metrics[bench_name] = info["metrics"][primary_key]

    detailed["summary"]["total_benchmarks"] = len(detailed["benchmarks"])
    detailed["summary"]["total_cases"] = sum(len(c) for c in benchmark_cases.values())
    detailed["summary"]["total_unified_cases"] = sum(
        len(c) for c in benchmark_unified_cases.values()
    )
    detailed["summary"]["primary_metrics"] = primary_metrics

    # 按定义顺序重排 benchmarks
    ordered_benchmarks = {}
    for bench_name in BENCHMARK_ORDER:
        if bench_name in detailed["benchmarks"]:
            ordered_benchmarks[bench_name] = detailed["benchmarks"][bench_name]
    for bench_name, info in detailed["benchmarks"].items():
        if bench_name not in ordered_benchmarks:
            ordered_benchmarks[bench_name] = info
    detailed["benchmarks"] = ordered_benchmarks

    # 写入 metrics.json（详细版）
    with open(result_dir / "metrics.json", "w", encoding="utf-8") as f:
        json.dump(detailed, f, indent=2, ensure_ascii=False)

    # 写入 overall.json（极简版，保留两位小数，按定义顺序，统一到 0~100 范围）
    overall_simple = {}
    for k, v in primary_metrics.items():
        # 如果是 0~1 范围的 benchmark，乘以 100
        if k in SCALE_TO_100:
            v = v * 100
        overall_simple[k] = round(v, 2)

    with open(result_dir / "overall.json", "w", encoding="utf-8") as f:
        json.dump(overall_simple, f, indent=2, ensure_ascii=False)

    # 打印汇总
    print(f"\n{'='*60}")
    print(f"SUMMARY - {result_dir.name}")
    print(f"{'='*60}")
    print(f"Benchmarks: {len(primary_metrics)} | Cases: {detailed['summary']['total_cases']}")
    print()
    for benchmark, score in primary_metrics.items():
        print(f"  {benchmark:40s} {score:.4f}")
    print(f"\nResults at: {result_dir}")


if __name__ == "__main__":
    if len(sys.argv) != 3:
        print("Usage: organize_results.py <source_dir> <result_dir>")
        print("  source_dir: VLMEvalKit working directory (with outputs/ and logs/)")
        print("  result_dir: final output directory")
        sys.exit(1)

    organize_results(sys.argv[1], sys.argv[2])
