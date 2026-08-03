from __future__ import annotations

import argparse
import shutil
from pathlib import Path
from typing import Any

from tools.cot_annotation.generators import GeneratorConfig, build_generator
from tools.cot_annotation.parsing import parse_judge
from tools.cot_annotation.sample_utils import (
    append_jsonl,
    difficulty_bucket,
    load_annotation_records,
    trajectory_l2,
    write_json,
)
from tools.cot_annotation.templates import visual_consistency_prompt


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Validate and bucket AutoVLA CoT annotations.")
    parser.add_argument("--annotations", required=True, help="annotations.jsonl or annotation dir.")
    parser.add_argument("--output-dir", required=True)
    parser.add_argument(
        "--judge-backend",
        choices=["heuristic", "dry_run", "hf_qwen", "openai_compatible", "gemini"],
        default="heuristic",
    )
    parser.add_argument("--model-path", default=None)
    parser.add_argument("--model", default=None)
    parser.add_argument("--base-url", default=None)
    parser.add_argument("--api-key", default=None)
    parser.add_argument("--api-key-env", default=None)
    parser.add_argument("--temperature", type=float, default=0.0)
    parser.add_argument("--max-new-tokens", type=int, default=512)
    parser.add_argument("--camera-keys", default="front_camera_paths,front_left_camera_paths,front_right_camera_paths")
    parser.add_argument("--max-frames-per-camera", type=int, default=4)
    parser.add_argument("--min-total-score", type=float, default=0.6)
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--overwrite", action="store_true")
    return parser.parse_args()


def structural_score(annotation: dict[str, Any]) -> float:
    keys = [
        "scene_description",
        "critical_object_description",
        "reasoning_on_intent",
        "best_driving_action",
    ]
    present = sum(1 for key in keys if len(str(annotation.get(key, "")).strip()) >= 20)
    return present / len(keys)


def trajectory_score(record: dict[str, Any]) -> float:
    sample = record.get("annotated_sample") or record.get("sample") or {}
    annotation = record.get("annotation") or {}
    pred = annotation.get("trajectory") or sample.get("pseudo_gt_trajectory")
    gt = sample.get("gt_trajectory")
    distance = trajectory_l2(pred, gt)
    if distance is None:
        return 0.75
    return max(0.0, min(1.0, 1.0 - distance / 8.0))


def heuristic_judge(record: dict[str, Any]) -> dict[str, Any]:
    sample = record.get("annotated_sample") or record.get("sample") or {}
    annotation = record.get("annotation") or {}
    s_score = structural_score(annotation)
    t_score = trajectory_score(record)
    action = str(annotation.get("best_driving_action", "")).lower()
    instruction = str(sample.get("instruction", "")).lower()
    action_match = 1.0
    if "left" in instruction and "right" in action:
        action_match = 0.3
    if "right" in instruction and "left" in action:
        action_match = 0.3
    visual = 0.5 * s_score + 0.5 * action_match
    total = 0.45 * visual + 0.35 * t_score + 0.20 * s_score
    return {
        "visual_consistency_score": visual,
        "trajectory_consistency_score": t_score,
        "structural_score": s_score,
        "total_score": total,
        "difficulty": difficulty_bucket(sample),
        "keep": total >= 0.6,
        "issues": [] if total >= 0.6 else ["heuristic score below threshold"],
    }


def build_cfg(args: argparse.Namespace) -> GeneratorConfig:
    camera_keys = [item.strip() for item in args.camera_keys.split(",") if item.strip()]
    return GeneratorConfig(
        backend=args.judge_backend,
        model=args.model,
        model_path=args.model_path,
        base_url=args.base_url,
        api_key=args.api_key,
        api_key_env=args.api_key_env,
        temperature=args.temperature,
        max_new_tokens=args.max_new_tokens,
        camera_keys=camera_keys,
        max_frames_per_camera=args.max_frames_per_camera,
    )


def main() -> None:
    args = parse_args()
    output_dir = Path(args.output_dir)
    if output_dir.exists() and args.overwrite:
        shutil.rmtree(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    manifest_path = output_dir / "validated.jsonl"
    kept_dir = output_dir / "kept_json"

    generator = None
    if args.judge_backend != "heuristic":
        generator = build_generator(build_cfg(args))

    count = 0
    kept = 0
    for record in load_annotation_records(Path(args.annotations)):
        if args.limit is not None and count >= args.limit:
            break
        sample = record.get("annotated_sample") or record.get("sample") or {}
        annotation = record.get("annotation") or {}
        token = str(record.get("token") or sample.get("token") or count)
        if generator is None:
            judge = heuristic_judge(record)
        else:
            prompt = visual_consistency_prompt(sample, annotation)
            judge = parse_judge(generator.generate(sample, prompt))
            s_score = structural_score(annotation)
            judge["structural_score"] = s_score
            judge["total_score"] = (
                0.45 * judge["visual_consistency_score"]
                + 0.35 * judge["trajectory_consistency_score"]
                + 0.20 * s_score
            )
        judge["keep"] = bool(judge.get("keep")) and judge["total_score"] >= args.min_total_score
        out = dict(record)
        out["validation"] = judge
        append_jsonl(manifest_path, out)
        if judge["keep"]:
            kept += 1
            write_json(kept_dir / judge["difficulty"] / f"{token}.json", sample)
        count += 1
    print(f"Validated {count} annotations; kept {kept}.")
    print(f"Validation manifest: {manifest_path}")


if __name__ == "__main__":
    main()
