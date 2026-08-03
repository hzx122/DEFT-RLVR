import json
import re


NUM_RE = r"-?\d+(?:\.\d+)?"
BBOX_RE = re.compile(
    rf'"bbox_2d"\s*:\s*\[\s*({NUM_RE})\s*,\s*({NUM_RE})\s*,\s*({NUM_RE})\s*,\s*({NUM_RE})\s*\]',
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


def _valid_bbox(bbox):
    if not isinstance(bbox, list | tuple) or len(bbox) != 4:
        return None
    try:
        parsed = [float(x) for x in bbox]
    except (TypeError, ValueError):
        return None
    if any(c < 0 or c > 1000 for c in parsed):
        return None
    if parsed[0] >= parsed[2] or parsed[1] >= parsed[3]:
        return None
    return parsed


def _bbox_from_item(item):
    if not isinstance(item, dict):
        return None
    if "bbox_2d" not in item or "label" not in item:
        return None
    if not isinstance(item["label"], str) or not item["label"]:
        return None
    return _valid_bbox(item["bbox_2d"])


def _parse_full_json(response_str):
    for candidate in _extract_json_candidates(response_str):
        try:
            parsed = json.loads(candidate)
        except json.JSONDecodeError:
            continue

        if isinstance(parsed, list):
            for item in reversed(parsed):
                bbox = _bbox_from_item(item)
                if bbox is not None:
                    return bbox
        elif isinstance(parsed, dict):
            bbox = _bbox_from_item(parsed)
            if bbox is not None:
                return bbox
    return None


def parse_bbox_from_response(response_str):
    bbox = _parse_full_json(response_str)
    if bbox is not None:
        return bbox

    matches = BBOX_RE.findall(response_str)
    if not matches:
        return None

    bbox = [float(x) for x in matches[-1]]
    if any(c < 0 or c > 1000 for c in bbox):
        return None
    if bbox[0] >= bbox[2] or bbox[1] >= bbox[3]:
        return None
    return bbox


def compute_iou(box_a, box_b):
    x1 = max(box_a[0], box_b[0])
    y1 = max(box_a[1], box_b[1])
    x2 = min(box_a[2], box_b[2])
    y2 = min(box_a[3], box_b[3])

    inter = max(0.0, x2 - x1) * max(0.0, y2 - y1)
    area_a = max(0.0, box_a[2] - box_a[0]) * max(0.0, box_a[3] - box_a[1])
    area_b = max(0.0, box_b[2] - box_b[0]) * max(0.0, box_b[3] - box_b[1])
    union = area_a + area_b - inter

    if union <= 0:
        return 0.0
    return inter / union


def compute_score(solution_str, ground_truth, **kwargs):
    pred = parse_bbox_from_response(solution_str)
    if pred is None:
        return 0.0

    gt_box = [float(x) for x in ground_truth["box"]]
    return compute_iou(pred, gt_box)
