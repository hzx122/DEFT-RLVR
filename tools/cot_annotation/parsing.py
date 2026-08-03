from __future__ import annotations

import json
import re
from typing import Any


def extract_json_object(text: str) -> dict[str, Any]:
    text = text.strip()
    if text.startswith("```"):
        text = re.sub(r"^```(?:json)?\s*", "", text)
        text = re.sub(r"\s*```$", "", text)
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        pass

    start = text.find("{")
    end = text.rfind("}")
    if start >= 0 and end > start:
        return json.loads(text[start : end + 1])
    raise ValueError("model output does not contain a JSON object")


def normalize_annotation(data: dict[str, Any]) -> dict[str, Any]:
    aliases = {
        "scene_analysis": "scene_description",
        "scene": "scene_description",
        "critical_objects": "critical_object_description",
        "critical_object_identification": "critical_object_description",
        "intent_reasoning": "reasoning_on_intent",
        "intention_reasoning": "reasoning_on_intent",
        "final_action_decision": "best_driving_action",
        "best_action": "best_driving_action",
    }
    normalized: dict[str, Any] = {}
    for key, value in data.items():
        normalized[aliases.get(key, key)] = value

    for key in [
        "scene_description",
        "critical_object_description",
        "reasoning_on_intent",
        "best_driving_action",
    ]:
        value = normalized.get(key, "")
        if isinstance(value, list):
            value = " ".join(str(item) for item in value)
        normalized[key] = str(value).strip()

    if "trajectory" in normalized:
        normalized["trajectory"] = normalize_trajectory(normalized["trajectory"])
    return normalized


def normalize_trajectory(value: Any) -> list[list[float]]:
    if isinstance(value, str):
        value = json.loads(value)
    trajectory = []
    for point in value:
        if isinstance(point, dict):
            x = point.get("x", 0.0)
            y = point.get("y", 0.0)
            yaw = point.get("yaw", point.get("heading", 0.0))
        else:
            x, y = point[0], point[1]
            yaw = point[2] if len(point) > 2 else 0.0
        trajectory.append([float(x), float(y), float(yaw)])
    return trajectory


def parse_annotation(text: str) -> dict[str, Any]:
    return normalize_annotation(extract_json_object(text))


def parse_judge(text: str) -> dict[str, Any]:
    data = extract_json_object(text)
    out = {
        "visual_consistency_score": float(data.get("visual_consistency_score", 0.0)),
        "trajectory_consistency_score": float(data.get("trajectory_consistency_score", 0.0)),
        "difficulty": str(data.get("difficulty", "medium")).lower(),
        "keep": coerce_bool(data.get("keep", False)),
        "issues": data.get("issues", []),
    }
    if out["difficulty"] not in {"easy", "medium", "hard"}:
        out["difficulty"] = "medium"
    out["visual_consistency_score"] = max(0.0, min(1.0, out["visual_consistency_score"]))
    out["trajectory_consistency_score"] = max(0.0, min(1.0, out["trajectory_consistency_score"]))
    return out


def coerce_bool(value: Any) -> bool:
    if isinstance(value, bool):
        return value
    if isinstance(value, (int, float)):
        return value != 0
    if isinstance(value, str):
        return value.strip().lower() in {"true", "1", "yes", "y", "keep"}
    return bool(value)
