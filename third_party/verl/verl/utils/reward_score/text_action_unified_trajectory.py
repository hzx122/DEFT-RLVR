"""Unified rule reward for Text Action trajectory generation.

This reward is intentionally separate from ``text_action_trajectory.py`` so
existing experiments keep their original behavior. It supports Text Action
datasets whose ground truth is a trajectory in any of these common formats:

- ``x1,y1|x2,y2|...``
- ``[x1,y1|x2,y2|...]``
- ``t=1s:(x,y) t=2s:(x,y) ...``
- ``[[x,y,yaw], ...]``

The scoring scales are inferred from the ground-truth trajectory, which makes
the reward usable across short 3m follow data, 5s parking-navigation data,
30m pedestrian-avoidance data, and R2R-style trajectories.
"""

from __future__ import annotations

import json
import math
import re
from typing import Any

FLOAT_RE = r"[-+]?(?:\d+(?:\.\d*)?|\.\d+)"
POINT_RE = re.compile(
    rf"[\[(]\s*({FLOAT_RE})\s*,\s*({FLOAT_RE})(?:\s*,\s*({FLOAT_RE}))?\s*[\])]"
)


def _extract_answer(text: str) -> tuple[str, bool]:
    match = re.search(r"<answer>\s*(.*?)\s*</answer>", str(text), flags=re.DOTALL)
    if match:
        return match.group(1).strip(), True
    return str(text).strip(), False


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

    answer, _ = _extract_answer(str(text))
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


def _wrap_angle(delta: float) -> float:
    return math.atan2(math.sin(delta), math.cos(delta))


def _linear_score(error: float, tolerance: float) -> float:
    return max(0.0, 1.0 - max(error, 0.0) / max(tolerance, 1e-6))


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


def _zero_score(
    reason: str,
    *,
    format_pass: int = 0,
    point_count: int = 0,
    gt_point_count: int = 0,
) -> dict[str, Any]:
    return {
        "score": 0.0,
        "format_pass": format_pass,
        "count_pass": 0.0,
        "geometry_score": 0.0,
        "ade_score": 0.0,
        "fde_score": 0.0,
        "yaw_score": 0.0,
        "ade_meters": -1.0,
        "fde_meters": -1.0,
        "ade_path_length_ratio": -1.0,
        "fde_path_length_ratio": -1.0,
        "yaw_error": -1.0,
        "point_count": point_count,
        "gt_point_count": gt_point_count,
        "gt_path_length": -1.0,
        "gt_path_length_meters": -1.0,
        "gt_mean_step": -1.0,
        "reason": reason,
    }


def compute_score(
    data_source: str | None = None,
    solution_str: str = "",
    ground_truth: Any = None,
    extra_info: dict[str, Any] | None = None,
    require_answer_tag: bool = True,
    geometry_tolerance: float = 0.20,
    yaw_weight: float = 0.10,
    yaw_tolerance: float = 0.30,
    **kwargs: Any,
) -> dict[str, Any]:
    """Return a 0..1 source-aware trajectory reward.

    The main reward intentionally keeps only five signals: answer/parse gate,
    exact point-count gate, normalized ADE/FDE, GT path-length normalization,
    and yaw when the ground truth includes yaw.
    """
    if "geometry_scale" in kwargs:
        geometry_tolerance = float(kwargs["geometry_scale"])
    if "yaw_scale" in kwargs:
        yaw_tolerance = float(kwargs["yaw_scale"])

    gt_points = _parse_points(_target_text(ground_truth))
    pred_points = _parse_points(solution_str)
    _, has_answer_tag = _extract_answer(str(solution_str))
    format_pass = 1 if (has_answer_tag or not require_answer_tag) else 0

    if format_pass == 0:
        return _zero_score("missing_answer_tag", point_count=len(pred_points), gt_point_count=len(gt_points))
    if not gt_points or not pred_points:
        return _zero_score(
            "parse_fail",
            format_pass=format_pass,
            point_count=len(pred_points),
            gt_point_count=len(gt_points),
        )
    if len(gt_points) < 2:
        return _zero_score(
            "gt_too_short",
            format_pass=format_pass,
            point_count=len(pred_points),
            gt_point_count=len(gt_points),
        )

    gt_count = len(gt_points)
    pred_count = len(pred_points)
    if pred_count != gt_count:
        return _zero_score(
            "count_mismatch",
            format_pass=format_pass,
            point_count=pred_count,
            gt_point_count=gt_count,
        )

    gt_scale = _trajectory_scale(gt_points)
    norm = gt_scale["norm"]

    distances = [_xy_distance(pred_points[i], gt_points[i]) for i in range(gt_count)]
    ade = sum(distances) / gt_count
    fde = _xy_distance(pred_points[-1], gt_points[-1])
    ade_ratio = ade / norm
    fde_ratio = fde / norm
    ade_score = _linear_score(ade_ratio, geometry_tolerance)
    fde_score = _linear_score(fde_ratio, geometry_tolerance)
    geometry_score = 0.60 * ade_score + 0.40 * fde_score

    gt_has_yaw = all(len(point) >= 3 for point in gt_points)
    pred_has_yaw = all(len(point) >= 3 for point in pred_points)
    if gt_has_yaw and pred_has_yaw:
        yaw_errors = [abs(_wrap_angle(pred_points[i][2] - gt_points[i][2])) for i in range(gt_count)]
        yaw_error = sum(yaw_errors) / gt_count
        yaw_score = _linear_score(yaw_error, yaw_tolerance)
        score = (1.0 - yaw_weight) * geometry_score + yaw_weight * yaw_score
    elif gt_has_yaw:
        yaw_error = math.pi
        yaw_score = 0.0
        score = 0.0
    else:
        yaw_error = 0.0
        yaw_score = 1.0
        score = geometry_score

    return {
        "score": float(score),
        "format_pass": format_pass,
        "count_pass": 1.0,
        "geometry_score": geometry_score,
        "ade_score": ade_score,
        "fde_score": fde_score,
        "yaw_score": yaw_score,
        "ade_meters": ade,
        "fde_meters": fde,
        "ade_path_length_ratio": ade_ratio,
        "fde_path_length_ratio": fde_ratio,
        "yaw_error": yaw_error,
        "point_count": pred_count,
        "gt_point_count": gt_count,
        "gt_path_length": gt_scale["path_length"],
        "gt_path_length_meters": gt_scale["path_length"],
        "gt_mean_step": gt_scale["mean_step"],
        "data_source": data_source,
    }
