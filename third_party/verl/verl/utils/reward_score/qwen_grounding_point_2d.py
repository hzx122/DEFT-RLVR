import math
import json
import re


DIST_THRESHOLD = 100
NUM_RE = r"-?\d+(?:\.\d+)?"
POINT_RE = re.compile(
    rf'"point_2d"\s*:\s*\[\s*({NUM_RE})\s*,\s*({NUM_RE})\s*\]',
    re.IGNORECASE,
)


def _extract_json_candidates(response_str):
    candidates = []
    for open_char, close_char in [("[", "]"), ("{", "}")]:
        start = response_str.rfind(open_char)
        end = response_str.rfind(close_char)
        if start >= 0 and end > start:
            candidates.append(response_str[start : end + 1])
    return candidates


def _valid_point(point):
    if not isinstance(point, list | tuple) or len(point) != 2:
        return None
    try:
        parsed = [float(point[0]), float(point[1])]
    except (TypeError, ValueError):
        return None
    if any(c < 0 or c > 1000 for c in parsed):
        return None
    return parsed


def _point_from_item(item):
    if not isinstance(item, dict):
        return None
    if "point_2d" not in item or "label" not in item:
        return None
    if not isinstance(item["label"], str) or not item["label"]:
        return None
    return _valid_point(item["point_2d"])


def _parse_full_json(response_str):
    for candidate in _extract_json_candidates(response_str):
        try:
            parsed = json.loads(candidate)
        except json.JSONDecodeError:
            continue

        if isinstance(parsed, list):
            for item in reversed(parsed):
                point = _point_from_item(item)
                if point is not None:
                    return point
        elif isinstance(parsed, dict):
            point = _point_from_item(parsed)
            if point is not None:
                return point
    return None


def parse_point_from_response(response_str):
    point = _parse_full_json(response_str)
    if point is not None:
        return point

    matches = POINT_RE.findall(response_str)
    if not matches:
        return None

    point = [float(x) for x in matches[-1]]
    if any(c < 0 or c > 1000 for c in point):
        return None
    return point


def compute_score(solution_str, ground_truth, **kwargs):
    pred = parse_point_from_response(solution_str)
    if pred is None:
        return 0.0

    gt_points = [[float(p[0]), float(p[1])] for p in ground_truth["points"]]
    min_dist = min(math.sqrt((pred[0] - gt[0]) ** 2 + (pred[1] - gt[1]) ** 2) for gt in gt_points)
    return max(0.0, 1.0 - min_dist / DIST_THRESHOLD)
