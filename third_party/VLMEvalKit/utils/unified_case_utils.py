import json
import sys

import pandas as pd


PREDICTION_SOURCE_FILE = "{model}_{benchmark}.xlsx"
UNIFIED_CASES_DIR = "cases_unified"


def is_present(value):
    """判断单元格是否有有效内容。"""
    if value is None:
        return False
    try:
        if pd.isna(value):
            return False
    except Exception:
        pass
    if isinstance(value, str):
        return value.strip() != ""
    if isinstance(value, (list, tuple, dict, set)):
        return len(value) > 0
    return True


def normalize_value(value):
    """把 pandas/numpy 值转成可 JSON 序列化的普通 Python 值。"""
    if isinstance(value, dict):
        return {str(k): normalize_value(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [normalize_value(v) for v in value]
    if not is_present(value):
        return None
    if hasattr(value, "item"):
        try:
            return value.item()
        except Exception:
            pass
    return value


def parse_json_cell(value):
    """解析 xlsx 中保存的 JSON 字符串字段。"""
    if not is_present(value):
        return None
    if isinstance(value, (list, dict)):
        return normalize_value(value)
    if isinstance(value, str):
        try:
            return normalize_value(json.loads(value))
        except Exception:
            return value
    return normalize_value(value)


def load_prediction_dataframe(t_dir, benchmark_name, read_xlsx):
    """读取原始预测文件，里面包含 request_messages 和原始 prediction。"""
    model_prefix = t_dir.parent.name  # vllm_default
    filename = PREDICTION_SOURCE_FILE.format(model=model_prefix, benchmark=benchmark_name)
    xlsx_path = t_dir / filename
    if not xlsx_path.exists():
        print(
            f"Warning: Missing prediction source for {benchmark_name}: {filename}",
            file=sys.stderr,
        )
        return None
    return read_xlsx(xlsx_path)


def merge_unified_dataframes(prediction_df, score_df, benchmark_name):
    """用预测文件做主表，合并评分文件新增列。"""
    if prediction_df is None:
        return score_df
    if score_df is None:
        return prediction_df
    if "index" not in prediction_df.columns or "index" not in score_df.columns:
        print(
            f"Warning: Cannot merge unified case sources for {benchmark_name}: no common index column",
            file=sys.stderr,
        )
        return prediction_df

    extra_cols = ["index"] + [
        col for col in score_df.columns
        if col != "index" and col not in prediction_df.columns
    ]
    return prediction_df.merge(score_df[extra_cols], on="index", how="left")


def pick_first_present(row, keys):
    for key in keys:
        if key in row and is_present(row[key]):
            return normalize_value(row[key])
    return None


def build_unified_case(row):
    """构造干净统一 case：prompt、response、ground_truth、score。"""
    prompt = parse_json_cell(row.get("request_messages"))
    if prompt is None:
        text_prompt = pick_first_present(row, ("prompt", "question"))
        prompt = [{"type": "text", "value": text_prompt}] if text_prompt is not None else None

    return {
        "prompt": prompt,
        "response": pick_first_present(row, ("prediction",)),
        "ground_truth": pick_first_present(row, ("answer", "mask")),
        "score": pick_first_present(row, ("hit", "score", "is_correct", "success")),
    }


def dataframe_to_unified_cases(df):
    if df is None:
        return []

    cases = []
    for _, row in df.iterrows():
        cases.append(build_unified_case(row.to_dict()))

    return cases
