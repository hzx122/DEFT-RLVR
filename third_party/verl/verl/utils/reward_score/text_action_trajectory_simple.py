"""Simplified reward for Text Action trajectory generation.

Score = 0.1 * format_score + 0.9 * trajectory_similarity by default.
This file can be loaded through:
  reward.custom_reward_function.path=/.../text_action_trajectory_simple.py
  reward.custom_reward_function.name=compute_score
"""

from __future__ import annotations

import math
import re
from typing import Any


FLOAT_RE = r"[-+]?(?:\d+(?:\.\d*)?|\.\d+)"
POINT_RE = re.compile(
    rf"[\[(]\s*({FLOAT_RE})\s*,\s*({FLOAT_RE})(?:\s*,\s*({FLOAT_RE}))?\s*[\])]"
)


def _extract_answer(text: str) -> tuple[str, bool]:
    match = re.search(r"<answer>\s*(.*?)\s*</answer>", text, flags=re.DOTALL)
    if match:
        return match.group(1).strip(), True
    return text.strip(), False


def _parse_points(text: str) -> list[list[float]]:
    answer, _ = _extract_answer(str(text))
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


def _target_text(ground_truth: Any) -> str:
    if isinstance(ground_truth, dict):
        return str(ground_truth.get("target", ""))
    return str(ground_truth)


def _xy_distance(a: list[float], b: list[float]) -> float:
    return math.hypot(a[0] - b[0], a[1] - b[1])


def _wrap_angle(delta: float) -> float:
    return math.atan2(math.sin(delta), math.cos(delta))


def _exp_score(error: float, scale: float) -> float:
    return math.exp(-max(error, 0.0) / max(scale, 1e-6))


def _clip(value: float, low: float = 0.0, high: float = 1.0) -> float:
    return max(low, min(high, value))


def _format_score(
    *,
    has_answer_tag: bool,
    pred_count: int,
    gt_count: int,
    count_tolerance: int,
    require_answer_tag: bool,
) -> float:
    tag_score = 1.0 if (has_answer_tag or not require_answer_tag) else 0.0
    parse_score = 1.0 if pred_count > 0 else 0.0
    count_score = 1.0 if (gt_count > 0 and abs(pred_count - gt_count) <= count_tolerance) else 0.0
    return 0.5 * tag_score + 0.25 * parse_score + 0.25 * count_score


def compute_score(
    data_source: str | None = None,
    solution_str: str = "",
    ground_truth: Any = None,
    extra_info: dict[str, Any] | None = None,
    ade_scale: float = 0.3,
    fde_scale: float = 0.5,
    yaw_scale: float = 0.3,
    format_weight: float = 0.1,
    trajectory_weight: float = 0.9,
    count_tolerance: int = 2,
    require_answer_tag: bool = True,
    **_: Any,
) -> dict[str, Any]:
    """Return a simple weighted reward: format 0.1, trajectory similarity 0.9."""

    gt_points = _parse_points(_target_text(ground_truth))
    pred_points = _parse_points(solution_str)
    _, has_answer_tag = _extract_answer(str(solution_str))

    gt_count = len(gt_points)
    pred_count = len(pred_points)
    format_score = _format_score(
        has_answer_tag=has_answer_tag,
        pred_count=pred_count,
        gt_count=gt_count,
        count_tolerance=count_tolerance,
        require_answer_tag=require_answer_tag,
    )

    if not gt_points or not pred_points:
        trajectory_score = 0.0
        ade = -1.0
        fde = -1.0
        yaw_error = -1.0
        ade_score = 0.0
        fde_score = 0.0
        yaw_score = 0.0
        count_score = 0.0
        coverage_score = 0.0
    else:
        n = min(gt_count, pred_count)
        xy_distances = [_xy_distance(pred_points[i], gt_points[i]) for i in range(n)]
        ade = sum(xy_distances) / n
        fde = _xy_distance(pred_points[-1], gt_points[-1])
        ade_score = _exp_score(ade, ade_scale)
        fde_score = _exp_score(fde, fde_scale)

        use_yaw = all(len(point) >= 3 for point in pred_points[:n]) and all(
            len(point) >= 3 for point in gt_points[:n]
        )
        if use_yaw:
            yaw_diffs = [_wrap_angle(pred_points[i][2] - gt_points[i][2]) for i in range(n)]
            yaw_error = sum(abs(diff) for diff in yaw_diffs) / n
            yaw_score = _exp_score(yaw_error, yaw_scale)
        else:
            yaw_error = -1.0
            yaw_score = 0.0

        count_score = _clip(1.0 - abs(pred_count - gt_count) / max(gt_count, 1))
        coverage_score = min(pred_count, gt_count) / max(gt_count, 1)
        similarity_score = 0.45 * ade_score + 0.45 * fde_score + 0.10 * yaw_score
        trajectory_score = similarity_score * count_score * coverage_score

    total_weight = max(format_weight + trajectory_weight, 1e-6)
    score = (format_weight * format_score + trajectory_weight * trajectory_score) / total_weight
    score = float(_clip(score))

    return {
        "score": score,
        "format_score": format_score,
        "trajectory_score": trajectory_score,
        "ade_score": ade_score,
        "fde_score": fde_score,
        "yaw_score": yaw_score,
        "count_score": count_score,
        "coverage_score": coverage_score,
        "ade_meters": ade,
        "fde_meters": fde,
        "yaw_error": yaw_error,
        "format_weight": format_weight,
        "trajectory_weight": trajectory_weight,
        "format_pass": 1 if format_score >= 1.0 else 0,
        "point_count": pred_count,
        "gt_point_count": gt_count,
    }
