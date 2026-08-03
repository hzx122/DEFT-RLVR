from __future__ import annotations

import argparse
import shutil
from pathlib import Path

from tools.cot_annotation.generators import GeneratorConfig, build_generator
from tools.cot_annotation.parsing import parse_annotation
from tools.cot_annotation.sample_utils import append_jsonl, iter_samples, write_json
from tools.cot_annotation.templates import (
    PROMPT_VERSION,
    format_cot,
    gt_guided_prompt,
    self_plan_prompt,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Generate AutoVLA-style CoT annotations.")
    parser.add_argument("--input", required=True, help="Input JSON directory, JSON file, or JSONL.")
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--mode", choices=["gt_guided", "self_plan"], default="gt_guided")
    parser.add_argument(
        "--backend",
        choices=["dry_run", "hf_qwen", "openai_compatible", "gemini"],
        default="hf_qwen",
    )
    parser.add_argument("--model-path", default=None)
    parser.add_argument("--model", default=None)
    parser.add_argument("--base-url", default=None)
    parser.add_argument("--api-key", default=None)
    parser.add_argument("--api-key-env", default=None)
    parser.add_argument("--temperature", type=float, default=0.0)
    parser.add_argument("--max-new-tokens", type=int, default=1024)
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--camera-keys", default="front_camera_paths,front_left_camera_paths,front_right_camera_paths")
    parser.add_argument("--max-frames-per-camera", type=int, default=4)
    parser.add_argument(
        "--use-pseudo-trajectory-as-gt",
        action="store_true",
        help="Only for self_plan: replace gt_trajectory in compatible JSON with generated trajectory.",
    )
    parser.add_argument("--overwrite", action="store_true")
    return parser.parse_args()


def build_cfg(args: argparse.Namespace) -> GeneratorConfig:
    camera_keys = [item.strip() for item in args.camera_keys.split(",") if item.strip()]
    return GeneratorConfig(
        backend=args.backend,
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
    records_path = output_dir / "annotations.jsonl"
    compatible_dir = output_dir / "compatible_json"
    errors_path = output_dir / "errors.jsonl"

    generator = build_generator(build_cfg(args))
    prompt_builder = gt_guided_prompt if args.mode == "gt_guided" else self_plan_prompt

    count = 0
    attempted = 0
    for source_path, sample in iter_samples(Path(args.input)):
        if args.limit is not None and attempted >= args.limit:
            break
        token = str(sample.get("token") or Path(source_path).stem)
        attempted += 1
        try:
            prompt = prompt_builder(sample)
            raw_text = generator.generate(sample, prompt)
            annotation = parse_annotation(raw_text)
            if args.mode == "self_plan" and len(annotation.get("trajectory") or []) != 10:
                raise ValueError("self_plan annotation must include exactly 10 trajectory points")
            cot_text = format_cot(annotation)

            annotated_sample = dict(sample)
            annotated_sample["cot_output"] = cot_text
            annotated_sample["annotation_meta"] = {
                "mode": args.mode,
                "backend": args.backend,
                "model": args.model or args.model_path,
                "prompt_version": PROMPT_VERSION,
                "gt_visible_to_annotator": args.mode == "gt_guided",
                "source_path": source_path,
            }
            if args.mode == "self_plan" and annotation.get("trajectory"):
                annotated_sample["pseudo_gt_trajectory"] = annotation["trajectory"]
                if args.use_pseudo_trajectory_as_gt:
                    annotated_sample["gt_trajectory"] = annotation["trajectory"]

            record = {
                "token": token,
                "source_path": source_path,
                "mode": args.mode,
                "backend": args.backend,
                "model": args.model or args.model_path,
                "prompt_version": PROMPT_VERSION,
                "raw_text": raw_text,
                "annotation": annotation,
                "annotated_sample": annotated_sample,
            }
            write_json(compatible_dir / f"{token}.json", annotated_sample)
            append_jsonl(records_path, record)
            count += 1
        except Exception as exc:
            append_jsonl(
                errors_path,
                {
                    "token": token,
                    "source_path": source_path,
                    "error_type": type(exc).__name__,
                    "error": str(exc),
                },
            )
    print(f"Wrote {count} annotations to {records_path}")
    print(f"Compatible JSON files are in {compatible_dir}")


if __name__ == "__main__":
    main()
