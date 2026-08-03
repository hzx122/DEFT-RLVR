"""Drive-R1-like reward for Text Action trajectory generation.

This reward keeps the four Drive-R1 reward components while adapting the
trajectory distance and meta-action labels to mixed Text Action data:

- trajectory reward: sigmoid mapping of aligned waypoint L2 distance
- meta-action reward: lateral and longitudinal decision match from CoT
- repetition reward: penalize repeated CoT n-grams
- format reward: require ``<think>`` and ``<answer>`` / ``<trajectory>`` tags

It is intentionally standalone so it can be loaded by Verl through
``reward.custom_reward_function.path``.
"""

from __future__ import annotations

import json
import math
import re
from collections import Counter
from typing import Any

FLOAT_RE = r"[-+]?(?:\d+(?:\.\d*)?|\.\d+)"
POINT_RE = re.compile(rf"[\[(]\s*({FLOAT_RE})\s*,\s*({FLOAT_RE})(?:\s*,\s*({FLOAT_RE}))?\s*[\])]")


def _extract_tag(text: str, tag: str) -> tuple[str, bool]:
    match = re.search(rf"<{tag}>\s*(.*?)\s*</{tag}>", str(text), flags=re.DOTALL | re.IGNORECASE)
    if match:
        return match.group(1).strip(), True
    return "", False


def _extract_trajectory_text(text: str) -> tuple[str, bool, str]:
    answer, has_answer = _extract_tag(text, "answer")
    if has_answer:
        return answer, True, "answer"
    trajectory, has_trajectory = _extract_tag(text, "trajectory")
    if has_trajectory:
        return trajectory, True, "trajectory"
    return str(text).strip(), False, ""


def _coerce_json_points(value: Any) -> list[list[float]]:
    if not isinstance(value, list):
        return []
    points: list[list[float]] = []
    for item in value:
        if not isinstance(item, (list, tuple)) or len(item) < 2:
            return []
        try:
            point = [float(item[0]), float(item[1])]
            if len(item) >= 3:
                point.append(float(item[2]))
        except (TypeError, ValueError):
            return []
        points.append(point)
    return points


def _parse_points(text: Any) -> list[list[float]]:
    if isinstance(text, list):
        return _coerce_json_points(text)

    answer, _, _ = _extract_trajectory_text(str(text))
    try:
        parsed = json.loads(answer)
    except Exception:
        parsed = None
    points = _coerce_json_points(parsed)
    if points:
        return points

    points = []
    for match in POINT_RE.finditer(answer):
        values = [float(x) for x in match.groups() if x is not None]
        if len(values) >= 2:
            points.append(values)
    if points:
        return points

    if "|" in answer:
        for segment in answer.split("|"):
            values = re.findall(FLOAT_RE, segment)
            if len(values) >= 2:
                points.append([float(values[0]), float(values[1])])
        if points:
            return points

    values = [float(x) for x in re.findall(FLOAT_RE, answer)]
    if len(values) >= 6 and len(values) % 3 == 0:
        return [[values[i], values[i + 1], values[i + 2]] for i in range(0, len(values), 3)]
    if len(values) >= 4 and len(values) % 2 == 0:
        return [[values[i], values[i + 1]] for i in range(0, len(values), 2)]
    return []


def _target_text(ground_truth: Any) -> Any:
    if isinstance(ground_truth, dict):
        if "points" in ground_truth:
            return ground_truth["points"]
        return ground_truth.get("target", "")
    return ground_truth


def _xy_distance(a: list[float], b: list[float]) -> float:
    return math.hypot(a[0] - b[0], a[1] - b[1])


def _path_length(points: list[list[float]]) -> float:
    if len(points) < 2:
        return 0.0
    return sum(_xy_distance(points[i + 1], points[i]) for i in range(len(points) - 1))


def _trajectory_scale(points: list[list[float]]) -> dict[str, float]:
    path_len = _path_length(points)
    displacement = _xy_distance(points[-1], points[0]) if len(points) > 1 else 0.0
    mean_step = path_len / max(len(points) - 1, 1)
    return {
        "path_length": path_len,
        "displacement": displacement,
        "mean_step": mean_step,
        "norm": max(path_len, displacement, mean_step, 1e-6),
    }


def _drive_r1_sigmoid(distance: float) -> float:
    # Equivalent to 2 * exp(-d) / (1 + exp(-d)), stable for large d.
    if distance > 60:
        return 0.0
    return 2.0 / (1.0 + math.exp(distance))


def _trajectory_reward(
    pred_points: list[list[float]],
    gt_points: list[list[float]],
    *,
    normalize_distance: bool,
) -> dict[str, float]:
    gt_count = len(gt_points)
    distances = [_xy_distance(pred_points[i], gt_points[i]) for i in range(gt_count)]
    ade = sum(distances) / gt_count
    fde = _xy_distance(pred_points[-1], gt_points[-1])
    raw_l2 = math.sqrt(sum(d * d for d in distances))
    rmse_l2 = raw_l2 / math.sqrt(gt_count)
    gt_scale = _trajectory_scale(gt_points)
    distance_for_reward = rmse_l2 / gt_scale["norm"] if normalize_distance else raw_l2
    return {
        "trajectory_score": _drive_r1_sigmoid(distance_for_reward),
        "trajectory_distance": distance_for_reward,
        "raw_l2_meters": raw_l2,
        "rmse_l2_meters": rmse_l2,
        "ade_meters": ade,
        "fde_meters": fde,
        "gt_path_length_meters": gt_scale["path_length"],
        "gt_mean_step": gt_scale["mean_step"],
    }


def _first_present(mapping: dict[str, Any], keys: tuple[str, ...]) -> Any:
    for key in keys:
        if key in mapping and mapping[key] not in (None, ""):
            return mapping[key]
    return None


def _normalize_lateral_label(value: Any) -> str | None:
    text = str(value).strip().lower()
    if text in {"left", "l", "左", "左侧", "左转", "向左", "左偏", "change_left"}:
        return "left"
    if text in {"right", "r", "右", "右侧", "右转", "向右", "右偏", "change_right"}:
        return "right"
    if text in {"straight", "center", "keep", "none", "直行", "保持", "居中", "不变道"}:
        return "straight"
    return None


def _normalize_longitudinal_label(value: Any) -> str | None:
    text = str(value).strip().lower()
    if text in {"forward", "front", "ahead", "go", "move", "前", "向前", "前进", "直行", "继续前进"}:
        return "forward"
    if text in {"backward", "back", "reverse", "后", "向后", "后退", "倒退"}:
        return "backward"
    if text in {"stop", "stay", "stationary", "none", "停", "停止", "原地", "保持不动"}:
        return "stop"
    return None


def _meta_from_dict(data: dict[str, Any], axis: str) -> str | None:
    keys = (
        (f"{axis}_meta_action", f"{axis}_action", axis)
        if axis == "lateral"
        else (f"{axis}_meta_action", f"{axis}_action", axis)
    )
    value = _first_present(data, keys)
    if value is None and isinstance(data.get("meta_action"), dict):
        value = _first_present(data["meta_action"], keys)
    if value is None and isinstance(data.get("meta_actions"), dict):
        value = _first_present(data["meta_actions"], keys)
    if axis == "lateral":
        return _normalize_lateral_label(value) if value is not None else None
    return _normalize_longitudinal_label(value) if value is not None else None


def _gt_meta_action(
    gt_points: list[list[float]],
    ground_truth: Any,
    extra_info: dict[str, Any] | None,
) -> tuple[str, str]:
    explicit_lateral = None
    explicit_longitudinal = None
    for source in (ground_truth, extra_info):
        if isinstance(source, dict):
            explicit_lateral = explicit_lateral or _meta_from_dict(source, "lateral")
            explicit_longitudinal = explicit_longitudinal or _meta_from_dict(source, "longitudinal")

    scale = _trajectory_scale(gt_points)
    threshold = max(0.10, 0.03 * scale["norm"])
    dx = gt_points[-1][0] - gt_points[0][0]
    dy = gt_points[-1][1] - gt_points[0][1]
    lateral = explicit_lateral
    if lateral is None:
        if dy > threshold:
            lateral = "left"
        elif dy < -threshold:
            lateral = "right"
        else:
            lateral = "straight"
    longitudinal = explicit_longitudinal
    if longitudinal is None:
        if dx > threshold:
            longitudinal = "forward"
        elif dx < -threshold:
            longitudinal = "backward"
        else:
            longitudinal = "stop"
    return lateral, longitudinal


LATERAL_PATTERNS = {
    "left": (
        r"(应|需要|需|向|往|朝|偏|转|规划|轨迹|路线|移动|行驶|进入|调整).{0,8}(左|left)",
        r"(左|left).{0,8}(转|偏|侧|调整|移动|行驶|进入|lane|turn)",
    ),
    "right": (
        r"(应|需要|需|向|往|朝|偏|转|规划|轨迹|路线|移动|行驶|进入|调整).{0,8}(右|right)",
        r"(右|right).{0,8}(转|偏|侧|调整|移动|行驶|进入|lane|turn)",
    ),
    "straight": (
        r"(保持|继续|沿|稳定|直|不).{0,10}(直行|前进|车道|方向|straight|forward|lane)",
        r"(直行|前进|straight).{0,10}(保持|继续|稳定|通过|行驶|移动)?",
    ),
}

LONGITUDINAL_PATTERNS = {
    "forward": (
        r"(应|需要|需|保持|继续|向|往|朝|规划|轨迹|路线|移动|行驶).{0,8}(前|前进|直行|forward|ahead)",
        r"(前进|向前|直行|forward|ahead).{0,8}(移动|行驶|推进|通过|保持|继续)?",
    ),
    "backward": (
        r"(应|需要|需|向|往|朝|规划|轨迹|路线|移动|行驶).{0,8}(后|后退|倒退|back|reverse)",
        r"(后退|向后|倒退|backward|reverse).{0,8}(移动|行驶|撤|退)?",
    ),
    "stop": (
        r"(应|需要|需|保持|选择|规划).{0,8}(停止|停车|原地|不动|减速至停|stop|stay)",
        r"(停止|停车|原地|不动|stop|stay).{0,8}(等待|保持)?",
    ),
}


def _match_patterns(text: str, patterns: tuple[str, ...]) -> bool:
    return any(re.search(pattern, text, flags=re.IGNORECASE) for pattern in patterns)


def _extract_meta_from_cot(solution_str: str) -> tuple[str | None, str | None, str]:
    think, has_think = _extract_tag(solution_str, "think")
    cot_text = think if has_think else re.sub(r"<answer>.*?</answer>", "", solution_str, flags=re.DOTALL | re.IGNORECASE)
    cot_text = re.sub(r"<trajectory>.*?</trajectory>", "", cot_text, flags=re.DOTALL | re.IGNORECASE)
    lateral_hits = [label for label, patterns in LATERAL_PATTERNS.items() if _match_patterns(cot_text, patterns)]
    longitudinal_hits = [label for label, patterns in LONGITUDINAL_PATTERNS.items() if _match_patterns(cot_text, patterns)]

    lateral = lateral_hits[0] if len(lateral_hits) == 1 else None
    longitudinal = longitudinal_hits[0] if len(longitudinal_hits) == 1 else None

    # In navigation CoT, "straight/forward" often appears once and can imply both axes.
    if lateral is None and "straight" in lateral_hits:
        lateral = "straight"
    if longitudinal is None and "forward" in longitudinal_hits:
        longitudinal = "forward"
    return lateral, longitudinal, cot_text


def _meta_action_reward(solution_str: str, gt_points: list[list[float]], ground_truth: Any, extra_info: dict[str, Any] | None):
    gt_lateral, gt_longitudinal = _gt_meta_action(gt_points, ground_truth, extra_info)
    pred_lateral, pred_longitudinal, cot_text = _extract_meta_from_cot(solution_str)
    lateral_score = 1.0 if pred_lateral == gt_lateral else 0.0
    longitudinal_score = 1.0 if pred_longitudinal == gt_longitudinal else 0.0
    return {
        "meta_action_score": 0.5 * lateral_score + 0.5 * longitudinal_score,
        "lateral_score": lateral_score,
        "longitudinal_score": longitudinal_score,
        "gt_lateral": gt_lateral,
        "gt_longitudinal": gt_longitudinal,
        "pred_lateral": pred_lateral or "unknown",
        "pred_longitudinal": pred_longitudinal or "unknown",
        "cot_text": cot_text,
    }


def _repetition_reward(text: str, ngram: int = 4) -> dict[str, float]:
    tokens = re.findall(r"[\w\u4e00-\u9fff]+", text.lower())
    if len(tokens) < ngram:
        return {"repetition_score": 1.0, "repeated_ngram_ratio": 0.0}
    ngrams = [tuple(tokens[i : i + ngram]) for i in range(len(tokens) - ngram + 1)]
    counts = Counter(ngrams)
    repeated = sum(count - 1 for count in counts.values() if count > 1)
    ratio = repeated / max(len(ngrams), 1)
    return {"repetition_score": max(0.0, 1.0 - ratio), "repeated_ngram_ratio": ratio}


def _format_reward(solution_str: str, pred_points: list[list[float]]) -> dict[str, float | int | str]:
    _, has_think = _extract_tag(solution_str, "think")
    _, has_traj_tag, tag_name = _extract_trajectory_text(solution_str)
    format_score = 1.0 if has_think and has_traj_tag else 0.0
    return {
        "format_score": format_score,
        "think_tag_pass": int(has_think),
        "trajectory_tag_pass": int(has_traj_tag),
        "trajectory_tag_name": tag_name,
        "parse_pass": int(bool(pred_points)),
    }


def _zero_score(reason: str, **fields: Any) -> dict[str, Any]:
    result = {
        "score": 0.0,
        "trajectory_score": 0.0,
        "meta_action_score": 0.0,
        "repetition_score": 0.0,
        "format_score": 0.0,
        "count_pass": 0.0,
        "reason": reason,
    }
    result.update(fields)
    return result


def compute_score(
    data_source: str | None = None,
    solution_str: str = "",
    ground_truth: Any = None,
    extra_info: dict[str, Any] | None = None,
    trajectory_weight: float = 1.0,
    meta_action_weight: float = 1.0,
    repetition_weight: float = 1.0,
    format_weight: float = 1.0,
    normalize_distance: bool = True,
    require_count_match: bool = True,
    **kwargs: Any,
) -> dict[str, Any]:
    """Compute Drive-R1-like weighted reward.

    Default ``score`` is an unnormalized weighted sum, matching the common Verl
    pattern where multiple reward functions/components are added. The returned
    ``normalized_score`` divides by positive component weights for dashboards.
    """
    gt_points = _parse_points(_target_text(ground_truth))
    pred_points = _parse_points(solution_str)
    format_part = _format_reward(solution_str, pred_points)

    if not gt_points or not pred_points:
        return _zero_score(
            "parse_fail",
            **format_part,
            point_count=len(pred_points),
            gt_point_count=len(gt_points),
            data_source=data_source,
        )
    if len(gt_points) < 2:
        return _zero_score(
            "gt_too_short",
            **format_part,
            point_count=len(pred_points),
            gt_point_count=len(gt_points),
            data_source=data_source,
        )
    if require_count_match and len(pred_points) != len(gt_points):
        return _zero_score(
            "count_mismatch",
            **format_part,
            point_count=len(pred_points),
            gt_point_count=len(gt_points),
            data_source=data_source,
        )

    usable_count = min(len(pred_points), len(gt_points))
    pred_aligned = pred_points[:usable_count]
    gt_aligned = gt_points[:usable_count]

    traj_part = _trajectory_reward(pred_aligned, gt_aligned, normalize_distance=bool(normalize_distance))
    meta_part = _meta_action_reward(solution_str, gt_aligned, ground_truth, extra_info)
    rep_part = _repetition_reward(meta_part["cot_text"])

    score = (
        float(trajectory_weight) * traj_part["trajectory_score"]
        + float(meta_action_weight) * meta_part["meta_action_score"]
        + float(repetition_weight) * rep_part["repetition_score"]
        + float(format_weight) * float(format_part["format_score"])
    )
    positive_weight_sum = sum(
        max(0.0, float(weight))
        for weight in (trajectory_weight, meta_action_weight, repetition_weight, format_weight)
    )
    normalized_score = score / positive_weight_sum if positive_weight_sum > 0 else score

    result = {
        "score": float(score),
        "normalized_score": float(normalized_score),
        "count_pass": 1.0 if len(pred_points) == len(gt_points) else 0.0,
        "point_count": len(pred_points),
        "gt_point_count": len(gt_points),
        "data_source": data_source,
        "reason": "ok",
        "trajectory_weight": float(trajectory_weight),
        "meta_action_weight": float(meta_action_weight),
        "repetition_weight": float(repetition_weight),
        "format_weight": float(format_weight),
        "normalize_distance": bool(normalize_distance),
    }
    result.update(format_part)
    result.update(traj_part)
    result.update({k: v for k, v in meta_part.items() if k != "cot_text"})
    result.update(rep_part)
    return result
