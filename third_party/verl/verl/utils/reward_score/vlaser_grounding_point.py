"""
Reward function for point grounding tasks.

Reward = max(0, 1 - min_dist_to_any_gt / DIST_THRESHOLD)

Coordinate system: normalized integers [0, 1000].
"""

import math
import re


DIST_THRESHOLD = 100  # 100 units in [0, 1000] = 10% tolerance


def parse_point_from_response(response_str):
    """Parse the first <point>[[x, y]]</point> from model response.

    Returns [x, y] or None.
    """
    match = re.search(r'<point>\[\[(\d+),\s*(\d+)', response_str)
    if match:
        return [int(match.group(1)), int(match.group(2))]
    return None


def compute_score(solution_str, ground_truth, **kwargs):
    """Compute point grounding reward.

    Args:
        solution_str: model response string
        ground_truth: dict with 'points': [[x1,y1], [x2,y2], ...]

    Returns:
        float reward in [0, 1]
    """
    pred = parse_point_from_response(solution_str)
    if pred is None:
        return 0.0

    gt_points = ground_truth['points']
    gt_points = [[int(p[0]), int(p[1])] for p in gt_points]

    min_dist = float('inf')
    for gt in gt_points:
        dist = math.sqrt((pred[0] - gt[0]) ** 2 + (pred[1] - gt[1]) ** 2)
        min_dist = min(min_dist, dist)

    return max(0.0, 1.0 - min_dist / DIST_THRESHOLD)
