"""
Reward function for bounding box grounding tasks.

Reward = IoU(predicted_box, gt_box)

Coordinate system: normalized integers [0, 1000].
"""

import re


def parse_box_from_response(response_str):
    """Parse the first <box>[[x1, y1, x2, y2]]</box> from model response.

    Returns [x1, y1, x2, y2] or None.
    """
    match = re.search(r'<box>\[\[(\d+),\s*(\d+),\s*(\d+),\s*(\d+)\]\]</box>', response_str)
    if match:
        return [int(match.group(i)) for i in range(1, 5)]
    return None


def compute_iou(box_a, box_b):
    """Compute IoU between two boxes [x1, y1, x2, y2]."""
    x1 = max(box_a[0], box_b[0])
    y1 = max(box_a[1], box_b[1])
    x2 = min(box_a[2], box_b[2])
    y2 = min(box_a[3], box_b[3])

    inter = max(0, x2 - x1) * max(0, y2 - y1)
    area_a = (box_a[2] - box_a[0]) * (box_a[3] - box_a[1])
    area_b = (box_b[2] - box_b[0]) * (box_b[3] - box_b[1])
    union = area_a + area_b - inter

    if union <= 0:
        return 0.0
    return inter / union


def compute_score(solution_str, ground_truth, **kwargs):
    """Compute box grounding reward.

    Args:
        solution_str: model response string
        ground_truth: dict with 'box': [x1, y1, x2, y2]

    Returns:
        float IoU in [0, 1]
    """
    pred = parse_box_from_response(solution_str)
    if pred is None:
        return 0.0

    gt_box = [int(x) for x in ground_truth['box']]
    return compute_iou(pred, gt_box)
