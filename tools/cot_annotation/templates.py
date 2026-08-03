from __future__ import annotations

from typing import Any

from tools.cot_annotation.sample_utils import derive_action_text, trajectory_summary


PROMPT_VERSION = "autovla_appendix_style_v1"


SYSTEM_PROMPT = (
    "You are an advanced full self-driving system and an expert autonomous-driving "
    "reasoning annotator. You will be provided with multi-view camera observations, "
    "vehicle states, and a high-level driving instruction. Produce concise, visually "
    "grounded driving reasoning in the AutoVLA appendix style."
)


def _state_text(sample: dict[str, Any]) -> str:
    velocity = sample.get("velocity", "")
    acceleration = sample.get("acceleration", "")
    instruction = sample.get("instruction", "")
    history = sample.get("his_trajectory", [])
    return (
        f"Driving instruction: {instruction}\n"
        f"Current velocity: {velocity}\n"
        f"Current acceleration: {acceleration}\n"
        f"History trajectory: {history}\n"
    )


def _trajectory_text(sample: dict[str, Any]) -> str:
    trajectory = sample.get("gt_trajectory", [])
    summary = trajectory_summary(trajectory)
    action = derive_action_text(sample, "gt_trajectory")
    return (
        f"Ground-truth future trajectory, 10 points over 5 seconds at 2 Hz: {trajectory}\n"
        f"Trajectory summary: {summary}\n"
        f"Ground-truth best driving action: {action}\n"
    )


def gt_guided_prompt(sample: dict[str, Any]) -> str:
    return (
        "Follow the AutoVLA supplementary reasoning format:\n"
        "1. Scene Description: describe traffic lights, lane markings, road layout, weather, "
        "and relevant objects from the visible camera views.\n"
        "2. Critical Object Description: identify two or three critical road users or map "
        "elements, their relative locations, expected behavior, and why they matter.\n"
        "3. Reasoning on Intent: connect the scene evidence, ego state, driving instruction, "
        "and ground-truth motion into a safe intent.\n"
        "4. Best Driving Action: choose one lateral action and one longitudinal action.\n\n"
        "Use the provided ground-truth future trajectory only as an annotation hint. Do not "
        "invent visual evidence that is not visible.\n\n"
        f"{_state_text(sample)}"
        f"{_trajectory_text(sample)}\n"
        "Return strict JSON with keys: scene_description, critical_object_description, "
        "reasoning_on_intent, best_driving_action. Do not include markdown fences."
    )


def self_plan_prompt(sample: dict[str, Any]) -> str:
    return (
        "Follow the AutoVLA supplementary reasoning format, but no ground-truth future "
        "trajectory is provided to you. Infer both the reasoning and a safe future ego "
        "trajectory from the visual evidence, ego state, and driving instruction.\n\n"
        "Output requirements:\n"
        "- trajectory must contain exactly 10 future points over 5 seconds at 2 Hz.\n"
        "- each point must be [x, y, yaw] in the ego frame, where x is forward and y is left.\n"
        "- keep the trajectory physically plausible and consistent with your reasoning.\n\n"
        f"{_state_text(sample)}\n"
        "Return strict JSON with keys: scene_description, critical_object_description, "
        "reasoning_on_intent, best_driving_action, trajectory. Do not include markdown fences."
    )


def visual_consistency_prompt(sample: dict[str, Any], annotation: dict[str, Any]) -> str:
    cot = format_cot(annotation)
    trajectory = annotation.get("trajectory") or sample.get("pseudo_gt_trajectory") or sample.get("gt_trajectory")
    return (
        "You are auditing an autonomous-driving CoT annotation against the visible camera "
        "observations. Check whether the reasoning mentions objects, lanes, traffic lights, "
        "and actions that are supported by the images and ego state.\n\n"
        f"{_state_text(sample)}"
        f"Proposed CoT:\n{cot}\n\n"
        f"Proposed trajectory: {trajectory}\n\n"
        "Return strict JSON with keys: visual_consistency_score, trajectory_consistency_score, "
        "difficulty, keep, issues. Scores must be between 0 and 1. difficulty must be one of "
        "easy, medium, hard. keep must be true only when the CoT is visually grounded and "
        "the action/trajectory is plausible."
    )


def format_cot(annotation: dict[str, Any]) -> str:
    scene = annotation.get("scene_description", "")
    objects = annotation.get("critical_object_description", "")
    intent = annotation.get("reasoning_on_intent", "")
    action = annotation.get("best_driving_action", "")
    return (
        "Scene Description:\n"
        f"{scene}\n\n"
        "Critical Object Description:\n"
        f"{objects}\n\n"
        "Reasoning on Intent:\n"
        f"{intent}\n\n"
        "Best Driving Action:\n"
        f"{action}"
    )
