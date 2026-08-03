"""Rule reward for Text Action trajectory generation.

This file can be loaded through:
  reward.custom_reward_function.path=/.../verl/verl/utils/reward_score/text_action_trajectory.py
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
    return math.sqrt((a[0] - b[0]) ** 2 + (a[1] - b[1]) ** 2)


def _wrap_angle(delta: float) -> float:
    return math.atan2(math.sin(delta), math.cos(delta))


def _exp_score(error: float, scale: float) -> float:
    return math.exp(-max(error, 0.0) / max(scale, 1e-6))


def _clip(value: float, low: float = 0.0, high: float = 1.0) -> float:
    return max(low, min(high, value))


def _zero_score(
    reason: str,
    *,
    format_pass: int = 0,
    count_pass: int = 0,
    point_count: int = 0,
    gt_point_count: int = 0,
) -> dict[str, Any]:
    return {
        "score": 0.0,
        "geometry_score": 0.0,
        "ade_score": 0.0,
        "fde_score": 0.0,
        "yaw_score": 0.0,
        "shape_score": 0.0,
        "geometry_gate": 0.0,
        "format_pass": format_pass,
        "count_pass": count_pass,
        "ade_meters": -1.0,
        "fde_meters": -1.0,
        "yaw_error": -1.0,
        "step_penalty": 1.0,
        "yaw_jump": 1.0,
        "point_count": point_count,
        "gt_point_count": gt_point_count,
        "reason": reason,
    }


def compute_score(
    data_source: str | None = None,
    solution_str: str = "",
    ground_truth: Any = None,
    extra_info: dict[str, Any] | None = None,
    ade_scale: float = 0.3,
    fde_scale: float = 0.5,
    yaw_scale: float = 0.3,
    target_step: float = 0.1,
    step_scale: float = 0.1,
    yaw_jump_scale: float = 0.5,
    count_tolerance: int = 2,
    geometry_weight: float = 0.5,
    yaw_score_weight: float = 0.2,
    shape_weight: float = 0.3,
    geometry_gate_power: float = 1.0,
    require_answer_tag: bool = True,
    **_: Any,
) -> dict[str, Any]:
    """Return a 0..1 reward that gates format/count before scoring quality."""

    gt_points = _parse_points(_target_text(ground_truth))
    pred_points = _parse_points(solution_str)
    _, has_answer_tag = _extract_answer(str(solution_str))
    format_pass = 1 if (has_answer_tag or not require_answer_tag) else 0

    if format_pass == 0:
        return _zero_score(
            "missing_answer_tag",
            format_pass=0,
            point_count=len(pred_points),
            gt_point_count=len(gt_points),
        )

    if not gt_points or not pred_points:
        return _zero_score(
            "parse_fail",
            format_pass=format_pass,
            point_count=len(pred_points),
            gt_point_count=len(gt_points),
        )

    gt_count = len(gt_points)
    pred_count = len(pred_points)
    count_pass = 1 if abs(pred_count - gt_count) <= count_tolerance else 0
    if count_pass == 0:
        return _zero_score(
            "count_mismatch",
            format_pass=format_pass,
            count_pass=0,
            point_count=pred_count,
            gt_point_count=gt_count,
        )

    n = min(gt_count, pred_count)
    xy_distances = [_xy_distance(pred_points[i], gt_points[i]) for i in range(n)]
    ade = sum(xy_distances) / n
    fde = _xy_distance(pred_points[-1], gt_points[-1])

    ade_score = _exp_score(ade, ade_scale)
    fde_score = _exp_score(fde, fde_scale)
    geometry_score = 0.5 * ade_score + 0.5 * fde_score

    use_yaw = all(len(point) >= 3 for point in pred_points[:n]) and all(
        len(point) >= 3 for point in gt_points[:n]
    )
    if use_yaw:
        yaw_diffs = [_wrap_angle(pred_points[i][2] - gt_points[i][2]) for i in range(n)]
        yaw_error = sum(abs(diff) for diff in yaw_diffs) / n
        yaw_score = _exp_score(yaw_error, yaw_scale)
    else:
        yaw_error = 0.0
        yaw_score = 1.0

    if pred_count > 1:
        step_lens = [_xy_distance(pred_points[i + 1], pred_points[i]) for i in range(pred_count - 1)]
        step_penalty = sum(_clip(abs(length - target_step) / max(step_scale, 1e-6)) for length in step_lens) / len(
            step_lens
        )
    else:
        step_penalty = 1.0

    if pred_count > 1 and all(len(point) >= 3 for point in pred_points):
        yaw_jumps = [_wrap_angle(pred_points[i + 1][2] - pred_points[i][2]) for i in range(pred_count - 1)]
        yaw_jump = sum(_clip(abs(diff) / max(yaw_jump_scale, 1e-6)) for diff in yaw_jumps) / len(yaw_jumps)
    else:
        yaw_jump = 0.0

    shape_score = _clip(1.0 - 0.5 * step_penalty - 0.5 * yaw_jump)
    total_weight = max(geometry_weight + yaw_score_weight + shape_weight, 1e-6)
    weighted_quality = (
        geometry_weight * geometry_score
        + yaw_score_weight * yaw_score
        + shape_weight * shape_score
    )
    quality = weighted_quality / total_weight
    geometry_gate = geometry_score ** max(geometry_gate_power, 0.0)
    score = float(format_pass * count_pass * geometry_gate * quality)

    return {
        "score": score,
        "geometry_score": geometry_score,
        "ade_score": ade_score,
        "fde_score": fde_score,
        "yaw_score": yaw_score,
        "shape_score": shape_score,
        "geometry_gate": geometry_gate,
        "format_pass": format_pass,
        "count_pass": count_pass,
        "ade_meters": ade,
        "fde_meters": fde,
        "yaw_error": yaw_error,
        "step_penalty": step_penalty,
        "yaw_jump": yaw_jump,
        "point_count": pred_count,
        "gt_point_count": gt_count,
    }
