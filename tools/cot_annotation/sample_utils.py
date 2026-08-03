from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any, Iterable


CAMERA_KEYS = [
    "front_camera_paths",
    "front_left_camera_paths",
    "front_right_camera_paths",
    "back_camera_paths",
    "back_left_camera_paths",
    "back_right_camera_paths",
    "left_camera_paths",
    "right_camera_paths",
]


def iter_json_paths(path: Path) -> list[Path]:
    if path.is_dir():
        return sorted(path.glob("*.json"))
    if path.suffix == ".jsonl":
        return [path]
    return [path]


def iter_samples(path: Path) -> Iterable[tuple[str, dict[str, Any]]]:
    for json_path in iter_json_paths(path):
        if json_path.suffix == ".jsonl":
            with json_path.open("r", encoding="utf-8") as f:
                for idx, line in enumerate(f):
                    if not line.strip():
                        continue
                    record = json.loads(line)
                    source = record.get("source_path") or f"{json_path}:{idx}"
                    sample = record.get("sample") or record.get("annotated_sample") or record
                    yield str(source), sample
        else:
            with json_path.open("r", encoding="utf-8") as f:
                yield str(json_path), json.load(f)


def load_annotation_records(path: Path) -> Iterable[dict[str, Any]]:
    if path.is_dir():
        for json_path in sorted(path.glob("*.json")):
            with json_path.open("r", encoding="utf-8") as f:
                data = json.load(f)
            if "annotation" in data or "annotated_sample" in data:
                yield data
            else:
                yield {
                    "source_path": str(json_path),
                    "annotated_sample": data,
                    "sample": data,
                    "annotation": {"cot_text": data.get("cot_output", "")},
                }
        return

    with path.open("r", encoding="utf-8") as f:
        if path.suffix == ".jsonl":
            for line in f:
                if line.strip():
                    yield json.loads(line)
        else:
            data = json.load(f)
            if isinstance(data, list):
                yield from data
            else:
                yield data


def write_json(path: Path, data: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        json.dump(data, f, indent=2, ensure_ascii=False)


def append_jsonl(path: Path, data: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as f:
        f.write(json.dumps(data, ensure_ascii=False) + "\n")


def select_camera_paths(
    sample: dict[str, Any],
    camera_keys: list[str] | None = None,
    max_frames_per_camera: int = 4,
) -> dict[str, list[str]]:
    selected: dict[str, list[str]] = {}
    keys = camera_keys or [
        "front_camera_paths",
        "front_left_camera_paths",
        "front_right_camera_paths",
    ]
    for key in keys:
        paths = sample.get(key) or []
        if not paths:
            continue
        if max_frames_per_camera <= 0:
            selected[key] = list(paths)
        else:
            selected[key] = list(paths)[-max_frames_per_camera:]
    return selected


def _as_float_pair(point: Any) -> tuple[float, float]:
    return float(point[0]), float(point[1])


def trajectory_summary(trajectory: list[Any] | None) -> dict[str, float]:
    if not trajectory:
        return {
            "final_x": 0.0,
            "final_y": 0.0,
            "final_yaw": 0.0,
            "max_abs_y": 0.0,
            "path_length": 0.0,
            "mean_step": 0.0,
        }
    points = [_as_float_pair(p) for p in trajectory]
    path_length = 0.0
    for prev, cur in zip(points, points[1:]):
        path_length += math.dist(prev, cur)
    final = trajectory[-1]
    steps = max(len(points) - 1, 1)
    return {
        "final_x": float(final[0]),
        "final_y": float(final[1]),
        "final_yaw": float(final[2]) if len(final) > 2 else 0.0,
        "max_abs_y": max(abs(float(p[1])) for p in trajectory),
        "path_length": path_length,
        "mean_step": path_length / steps,
    }


def derive_action_text(sample: dict[str, Any], trajectory_key: str = "gt_trajectory") -> str:
    traj = sample.get(trajectory_key) or sample.get("pseudo_gt_trajectory") or []
    summary = trajectory_summary(traj)
    instruction = str(sample.get("instruction", "")).lower()

    if abs(summary["final_y"]) > 3.0:
        lateral = "change lane to left" if summary["final_y"] > 0 else "change lane to right"
    elif "left" in instruction:
        lateral = "turn left"
    elif "right" in instruction:
        lateral = "turn right"
    else:
        lateral = "move forward"

    velocity = sample.get("velocity") or [0.0, 0.0]
    if isinstance(velocity, (int, float)):
        speed = float(velocity)
    else:
        speed = math.sqrt(float(velocity[0]) ** 2 + float(velocity[1]) ** 2)
    mean_step = summary["mean_step"]
    if summary["path_length"] < 0.8:
        longitudinal = "stop"
    elif mean_step < max(speed * 0.5 * 0.55, 0.7):
        longitudinal = "deceleration"
    elif mean_step > max(speed * 0.5 * 1.25, 1.2):
        longitudinal = "acceleration"
    else:
        longitudinal = "maintain constant speed"
    return f"{lateral} with {longitudinal}"


def difficulty_bucket(sample: dict[str, Any], trajectory_key: str = "gt_trajectory") -> str:
    traj = sample.get(trajectory_key) or sample.get("pseudo_gt_trajectory") or []
    summary = trajectory_summary(traj)
    instruction = str(sample.get("instruction", "")).lower()
    score = 0
    if any(word in instruction for word in ("left", "right", "change")):
        score += 1
    if summary["max_abs_y"] > 1.5 or abs(summary["final_yaw"]) > 0.25:
        score += 1
    if summary["path_length"] < 1.0 or summary["mean_step"] > 3.5:
        score += 1
    if score <= 0:
        return "easy"
    if score == 1:
        return "medium"
    return "hard"


def trajectory_l2(pred: list[Any] | None, gt: list[Any] | None) -> float | None:
    if not pred or not gt:
        return None
    n = min(len(pred), len(gt))
    if n == 0:
        return None
    total = 0.0
    for p, g in zip(pred[:n], gt[:n]):
        total += math.dist(_as_float_pair(p), _as_float_pair(g))
    return total / n
