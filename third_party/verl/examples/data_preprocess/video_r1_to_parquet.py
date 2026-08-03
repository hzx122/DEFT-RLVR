#!/usr/bin/env python3
"""Convert Video-R1 JSON data to the Verl RLHF parquet schema."""

import argparse
import json
import os
import random
import re
from pathlib import Path

import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq


QUESTION_TEMPLATE = (
    "{Question}\n"
    "Please think about this question as if you were a human pondering deeply. "
    "Engage in an internal dialogue using expressions such as 'let me think', 'wait', 'Hmm', 'oh, I see', 'let's break it down', etc, or other natural language thought expressions "
    "It's encouraged to include self-reflection or verification in the reasoning process. "
    "Provide your detailed reasoning between the <think> </think> tags, and then give your final answer between the <answer> </answer> tags."
)

TYPE_TEMPLATE = {
    "multiple choice": " Please provide only the single option letter (e.g., A, B, C, D, etc.) within the <answer> </answer> tags.",
    "numerical": " Please provide the numerical value (e.g., 42 or 3.14) within the <answer> </answer> tags.",
    "OCR": " Please transcribe text from the image/video clearly and provide your text answer within the <answer> </answer> tags.",
    "free-form": " Please provide your text answer within the <answer> </answer> tags.",
    "regression": " Please provide the numerical value (e.g., 42 or 3.14) within the <answer> </answer> tags.",
}


def extract_answer(solution: str) -> str:
    match = re.search(r"<answer>\s*(.*?)\s*</answer>", solution or "", re.DOTALL)
    return match.group(1).strip() if match else (solution or "").strip()


def as_file_uri(path: str, use_file_uri: bool) -> str:
    if not use_file_uri:
        return path
    if path.startswith(("file://", "http://", "https://")):
        return path
    return f"file://{path}"


def build_record(
    example: dict,
    idx: int,
    split: str,
    media_base_path: str,
    use_file_uri: bool,
    fps: float,
    min_frames: int,
    max_frames: int,
    min_pixels: int,
    max_pixels: int,
) -> dict:
    problem_type = example.get("problem_type", "multiple choice")
    data_type = example.get("data_type", "image")

    if problem_type == "multiple choice" and example.get("options"):
        question = example["problem"] + "\nOptions:\n" + "\n".join(example["options"])
    else:
        question = example["problem"]

    type_instruction = TYPE_TEMPLATE.get(problem_type, TYPE_TEMPLATE["free-form"])
    question_with_instruction = QUESTION_TEMPLATE.format(Question=question) + type_instruction
    placeholder = "<video>" if data_type == "video" else "<image>"

    rel_media_path = example.get("path", "").strip()
    rel_media_path = rel_media_path[2:] if rel_media_path.startswith("./") else rel_media_path.lstrip("/")
    full_media_path = os.path.abspath(os.path.join(media_base_path, rel_media_path))
    media_uri = as_file_uri(full_media_path, use_file_uri)

    solution = example.get("solution", "")
    answer = extract_answer(solution)
    ground_truth = {"target": answer, "problem_type": problem_type}

    record = {
        "data_source": "video_r1",
        "prompt": [{"role": "user", "content": f"{placeholder} {question_with_instruction}"}],
        "ability": "video_reasoning",
        "reward_model": {"style": "rule", "ground_truth": ground_truth},
        "extra_info": {
            "split": split,
            "index": idx,
            "problem_id": example.get("problem_id", idx),
            "answer": answer,
            "solution": solution,
            "question": example.get("problem", ""),
            "problem_type": problem_type,
            "data_type": data_type,
            "path": rel_media_path,
            "media_path": full_media_path,
            "original_data_source": example.get("data_source", ""),
        },
        "images": [],
        "videos": [],
    }

    if data_type == "video":
        record["videos"] = [
            {
                "video": media_uri,
                "fps": fps,
                "min_frames": min_frames,
                "max_frames": max_frames,
                "min_pixels": min_pixels,
                "max_pixels": max_pixels,
            }
        ]
    else:
        record["images"] = [{"image": media_uri, "min_pixels": min_pixels, "max_pixels": max_pixels}]

    return record


def write_parquet(records: list[dict], output_path: str):
    Path(output_path).parent.mkdir(parents=True, exist_ok=True)
    print(f"Writing {len(records)} records to {output_path}...")
    table = pa.Table.from_pandas(pd.DataFrame(records), preserve_index=False)
    pq.write_table(table, output_path)


def convert_video_r1_to_verl(
    input_json: str,
    train_output: str,
    val_output: str | None = None,
    media_base_path: str | None = None,
    val_size: int = 1024,
    max_samples: int = -1,
    seed: int = 42,
    use_file_uri: bool = True,
    fps: float = 2.0,
    min_frames: int = 4,
    max_frames: int = 32,
    min_pixels: int = 3136,
    max_pixels: int = 501760,
):
    """Convert Video-R1 JSON to Verl train/validation parquets."""
    if media_base_path is None:
        media_base_path = os.path.dirname(os.path.abspath(input_json))

    print(f"Loading {input_json}...")
    with open(input_json, "r", encoding="utf-8") as f:
        data = json.load(f)

    if max_samples > 0:
        data = data[:max_samples]

    indices = list(range(len(data)))
    random.Random(seed).shuffle(indices)
    val_count = min(max(0, val_size), len(indices))
    val_indices = set(indices[:val_count]) if val_output else set()

    train_records, val_records = [], []
    for idx, example in enumerate(data):
        split = "val" if idx in val_indices else "train"
        record = build_record(
            example=example,
            idx=idx,
            split=split,
            media_base_path=media_base_path,
            use_file_uri=use_file_uri,
            fps=fps,
            min_frames=min_frames,
            max_frames=max_frames,
            min_pixels=min_pixels,
            max_pixels=max_pixels,
        )
        if split == "val":
            val_records.append(record)
        else:
            train_records.append(record)

        if (idx + 1) % 10000 == 0:
            print(f"Processed {idx + 1}/{len(data)} examples...")

    write_parquet(train_records, train_output)
    if val_output:
        write_parquet(val_records, val_output)

    print("Done.")
    print(json.dumps((val_records or train_records)[0], indent=2, ensure_ascii=False))


def main():
    parser = argparse.ArgumentParser(description="Convert Video-R1 JSON to Verl Parquet format")
    parser.add_argument("--input", type=str, required=True, help="Input Video-R1 JSON file")
    parser.add_argument("--output", type=str, default=None, help="Deprecated alias for --train-output")
    parser.add_argument("--train-output", type=str, default=None, help="Output train Parquet file")
    parser.add_argument("--val-output", type=str, default=None, help="Output validation Parquet file")
    parser.add_argument(
        "--media-base-path",
        type=str,
        default=None,
        help="Base path for media files (default: same directory as --input)",
    )
    parser.add_argument("--val-size", type=int, default=1024, help="Validation examples to split from input")
    parser.add_argument("--max-samples", type=int, default=-1, help="Optional cap for smoke tests")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--no-file-uri", action="store_true", help="Store plain paths instead of file:// URIs")
    parser.add_argument("--fps", type=float, default=2.0)
    parser.add_argument("--min-frames", type=int, default=4)
    parser.add_argument("--max-frames", type=int, default=32)
    parser.add_argument("--min-pixels", type=int, default=3136)
    parser.add_argument("--max-pixels", type=int, default=501760)

    args = parser.parse_args()
    train_output = args.train_output or args.output
    if not train_output:
        raise ValueError("Please provide --train-output or --output")

    convert_video_r1_to_verl(
        input_json=args.input,
        train_output=train_output,
        val_output=args.val_output,
        media_base_path=args.media_base_path,
        val_size=args.val_size,
        max_samples=args.max_samples,
        seed=args.seed,
        use_file_uri=not args.no_file_uri,
        fps=args.fps,
        min_frames=args.min_frames,
        max_frames=args.max_frames,
        min_pixels=args.min_pixels,
        max_pixels=args.max_pixels,
    )


if __name__ == "__main__":
    main()
