from __future__ import annotations

import argparse
import shutil
from collections import defaultdict
from pathlib import Path

from tools.cot_annotation.sample_utils import load_annotation_records, write_json


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Select validated CoT data per difficulty bucket.")
    parser.add_argument("--validated", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--max-per-bucket", type=int, default=100)
    parser.add_argument("--min-total-score", type=float, default=0.7)
    parser.add_argument("--min-visual-score", type=float, default=0.6)
    parser.add_argument("--buckets", default="easy,medium,hard")
    parser.add_argument("--overwrite", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    output_dir = Path(args.output_dir)
    if output_dir.exists() and args.overwrite:
        shutil.rmtree(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    buckets = {item.strip() for item in args.buckets.split(",") if item.strip()}
    grouped: dict[str, list[dict]] = defaultdict(list)

    for record in load_annotation_records(Path(args.validated)):
        validation = record.get("validation") or {}
        bucket = validation.get("difficulty", "medium")
        if bucket not in buckets:
            continue
        if not validation.get("keep", False):
            continue
        if float(validation.get("total_score", 0.0)) < args.min_total_score:
            continue
        if float(validation.get("visual_consistency_score", 0.0)) < args.min_visual_score:
            continue
        grouped[bucket].append(record)

    selected_manifest = []
    for bucket, records in grouped.items():
        records = sorted(
            records,
            key=lambda item: item.get("validation", {}).get("total_score", 0.0),
            reverse=True,
        )[: args.max_per_bucket]
        for record in records:
            sample = record.get("annotated_sample") or record.get("sample") or {}
            token = str(record.get("token") or sample.get("token") or len(selected_manifest))
            write_json(output_dir / bucket / f"{token}.json", sample)
            selected_manifest.append(
                {
                    "token": token,
                    "bucket": bucket,
                    "score": record.get("validation", {}).get("total_score", 0.0),
                    "path": str(output_dir / bucket / f"{token}.json"),
                }
            )
    write_json(output_dir / "selected_manifest.json", {"selected": selected_manifest})
    print(f"Selected {len(selected_manifest)} samples into {output_dir}")


if __name__ == "__main__":
    main()
