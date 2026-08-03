#!/usr/bin/env python3
"""Convert VL unified JSONL into Verl-native RL or SFT data.

The converter keeps media lazy. Internal H265/DATS videos are written as a
small descriptor under ``videos[*].video`` and are decoded later by Verl's
dataset/vision preprocessing path, immediately before processor/model inputs
are built.
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Any


SYSTEM_PROMPT = (
    "You are an Advanced Driver Assistance and Full Self-Driving System. "
    "Follow the user instruction and answer in the requested format."
)


def _file_uri(path: str) -> str:
    return path if path.startswith("file://") else f"file://{path}"


def _role(value: str) -> str:
    value = str(value).lower()
    if value in {"human", "user"}:
        return "user"
    if value in {"gpt", "assistant"}:
        return "assistant"
    if value == "system":
        return "system"
    return value


def _messages(record: dict[str, Any], *, include_assistant: bool, merge_system: bool = False) -> list[dict[str, str]]:
    messages: list[dict[str, str]] = []
    if not merge_system:
        messages.append({"role": "system", "content": SYSTEM_PROMPT})
    first_user_done = False
    for turn in record.get("conversations") or []:
        role = _role(turn.get("role", turn.get("from", "")))
        if role == "assistant" and not include_assistant:
            continue
        if role not in {"system", "user", "assistant"}:
            continue
        content = str(turn.get("content", turn.get("value", "")))
        # SFT + merge_system: 不发独立 system 消息, 把 SYSTEM_PROMPT 前缀并进第一条 user 内容。
        # 原因: Qwen3.5 chat_template 对单条 system 消息调 apply_chat_template 会报
        # "No user query" / (verl dummy 兜底后) "System message must be at the beginning";
        # 合并进 user 则单消息渲染 OK, 且 verl 的 assistant 单消息由其 dummy-user 兜底覆盖。
        if merge_system and role == "user" and not first_user_done:
            content = SYSTEM_PROMPT + "\n\n" + content
            first_user_done = True
        messages.append({"role": role, "content": content})
    return messages


def _norm2(values: Any) -> float:
    if not isinstance(values, (list, tuple)) or not values:
        return 0.0
    if len(values) >= 2:
        return math.sqrt(float(values[0]) ** 2 + float(values[1]) ** 2)
    return float(values[0])


def _image_item(item: Any, *, min_pixels: int, max_pixels: int) -> dict[str, Any]:
    if isinstance(item, str):
        path = item
    elif isinstance(item, dict):
        path = str(item.get("path") or item.get("image") or "")
    else:
        path = ""
    if not path:
        raise ValueError(f"Cannot convert image item without path: {item!r}")
    return {"image": _file_uri(path), "min_pixels": min_pixels, "max_pixels": max_pixels}


def _video_item(item: Any, *, min_pixels: int, max_pixels: int, sample_fps: float) -> dict[str, Any]:
    if isinstance(item, str):
        return {"video": _file_uri(item), "fps": sample_fps, "min_pixels": min_pixels, "max_pixels": max_pixels}
    if not isinstance(item, dict):
        raise ValueError(f"Unsupported video item type: {type(item)}")

    path = str(item.get("path") or "")
    asset_id = str(item.get("asset_id") or "")
    cam_id = str(item.get("cam_id") or "")
    timestamps = item.get("sample_timestamps") or []
    metadata = item.get("metadata") if isinstance(item.get("metadata"), dict) else {}
    if not path and asset_id and cam_id and timestamps:
        descriptor = {
            "path": path,
            "asset_id": asset_id,
            "cam_id": cam_id,
            "sample_timestamps": list(timestamps),
            "resolution": item.get("resolution"),
            "metadata": metadata,
        }
        return {
            "video": descriptor,
            "vl_unified_internal": True,
            "sample_fps": sample_fps,
            "raw_fps": sample_fps,
            "min_pixels": min_pixels,
            "max_pixels": max_pixels,
        }
    if path:
        out = {"video": _file_uri(path), "fps": sample_fps, "min_pixels": min_pixels, "max_pixels": max_pixels}
        if timestamps:
            out["sample_timestamps"] = list(timestamps)
        return out
    raise ValueError(f"Cannot convert video item without path or internal descriptor: {item!r}")


def _media(record: dict[str, Any], *, min_pixels: int, max_pixels: int, video_min_pixels: int, video_max_pixels: int) -> tuple[list[dict], list[dict]]:
    images: list[dict[str, Any]] = []
    videos: list[dict[str, Any]] = []
    image_field = record.get("image")
    if image_field:
        image_items = image_field if isinstance(image_field, list) else [image_field]
        images = [_image_item(item, min_pixels=min_pixels, max_pixels=max_pixels) for item in image_items]

    video_field = record.get("video")
    if video_field:
        video_items = video_field if isinstance(video_field, list) else [video_field]
        videos = [
            _video_item(item, min_pixels=video_min_pixels, max_pixels=video_max_pixels, sample_fps=2.0)
            for item in video_items
        ]
    return images, videos


def _assistant_answer(record: dict[str, Any]) -> str:
    for turn in reversed(record.get("conversations") or []):
        if _role(turn.get("role", turn.get("from", ""))) == "assistant":
            return str(turn.get("content", turn.get("value", "")))
    return ""


def _source(record: dict[str, Any]) -> str:
    metadata = record.get("metadata") if isinstance(record.get("metadata"), dict) else {}
    return str(metadata.get("mix_source") or metadata.get("data_source") or record.get("dataset_name") or "vl_unified")


def _task_type(record: dict[str, Any]) -> str:
    metadata = record.get("metadata") if isinstance(record.get("metadata"), dict) else {}
    return str(metadata.get("task_type") or "unknown")


def convert_record(record: dict[str, Any], index: int, args: argparse.Namespace) -> dict[str, Any] | None:
    images, videos = _media(
        record,
        min_pixels=args.image_min_pixels,
        max_pixels=args.image_max_pixels,
        video_min_pixels=args.video_min_pixels,
        video_max_pixels=args.video_max_pixels,
    )
    if args.require_media and not images and not videos:
        return None

    token = str(record.get("token") or record.get("id") or index)
    metadata = record.get("metadata") if isinstance(record.get("metadata"), dict) else {}
    base = {
        "data_source": _source(record),
        "images": images,
        "videos": videos,
        "extra_info": {
            "index": index,
            "token": token,
            "id": str(record.get("id") or token),
            "task_type": _task_type(record),
            "mix_source": _source(record),
            "dataset_name": str(record.get("dataset_name") or ""),
            "velocity": record.get("velocity"),
            "acceleration": record.get("acceleration"),
            "velocity_norm": _norm2(record.get("velocity")),
            "acceleration_norm": _norm2(record.get("acceleration")),
            "trajectory_num_poses": len(record.get("gt_trajectory") or record.get("future_trajectory") or []),
            "trajectory_interval_length": metadata.get("waypoint_interval_s", 0.5),
        },
    }

    if args.target == "sft":
        messages = _messages(record, include_assistant=True, merge_system=args.merge_system)
        if not any(message["role"] == "assistant" for message in messages):
            return None
        return {**base, "messages": messages}

    gt = {
        "token": token,
        "task_type": _task_type(record),
        "trajectory": record.get("gt_trajectory") or record.get("future_trajectory") or [],
        "answer": _assistant_answer(record),
        "traj_token_id": record.get("traj_token_id"),
        "traj_special_token": record.get("traj_special_token"),
    }
    return {
        **base,
        "prompt": _messages(record, include_assistant=False),
        "reward_model": {"style": "rule", "ground_truth": gt},
    }


def _write_jsonl(records: list[dict[str, Any]], output: Path) -> None:
    with output.open("w", encoding="utf-8") as f:
        for record in records:
            f.write(json.dumps(record, ensure_ascii=False) + "\n")


def _write_parquet(records: list[dict[str, Any]], output: Path, *, serialize_cols: bool = False) -> None:
    import pandas as pd

    df = pd.DataFrame(records)
    if serialize_cols:
        # 把嵌套 dict/list 列序列化成 JSON 字符串, 规避 pyarrow 对跨行 str-vs-dict 混合形状的
        # struct schema 推断冲突(如 AutoVLA video: 有的样本 video["video"]=file_uri str,
        # 有的是 internal descriptor dict -> 同一 struct 字段类型不一致 -> to_parquet 失败)。
        # 读侧由 DistillSFTDataset 反序列化(见 tools/verl_sft/distill_sft_dataset.py)。
        for col in ("videos", "images", "extra_info", "messages"):
            if col in df.columns:
                df[col] = df[col].map(lambda v: json.dumps(v, ensure_ascii=False) if v is not None else None)
    df.to_parquet(output, index=False)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--target", choices=["rl", "sft"], required=True)
    parser.add_argument("--format", choices=["jsonl", "parquet"], default=None)
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--require-media", action="store_true")
    parser.add_argument("--image-min-pixels", type=int, default=28 * 28 * 64)
    parser.add_argument("--image-max-pixels", type=int, default=28 * 28 * 64)
    parser.add_argument("--video-min-pixels", type=int, default=28 * 28 * 64)
    parser.add_argument("--video-max-pixels", type=int, default=28 * 28 * 64)
    parser.add_argument("--merge-system", action="store_true",
                        help="SFT: 不发独立 system 消息, 把 SYSTEM_PROMPT 并进第一条 user 内容(规避 Qwen3.5 单条 system 消息 apply_chat_template 报错)。")
    parser.add_argument("--serialize-cols", action="store_true",
                        help="parquet 输出时把 videos/images/extra_info/messages 列序列化成 JSON 字符串, "
                             "规避 AutoVLA video 跨行 str-vs-dict 混合形状的 pyarrow struct 推断冲突。"
                             "读侧需用 DistillSFTDataset(tools/verl_sft/distill_sft_dataset.py)反序列化。")
    args = parser.parse_args()

    output_format = args.format or ("parquet" if args.output.suffix == ".parquet" else "jsonl")
    records: list[dict[str, Any]] = []
    stats = {"read": 0, "written": 0, "skipped": 0}
    with args.input.open("r", encoding="utf-8") as f:
        for line in f:
            if args.limit is not None and stats["written"] >= args.limit:
                break
            if not line.strip():
                continue
            stats["read"] += 1
            converted = convert_record(json.loads(line), index=stats["read"] - 1, args=args)
            if converted is None:
                stats["skipped"] += 1
                continue
            records.append(converted)
            stats["written"] += 1

    args.output.parent.mkdir(parents=True, exist_ok=True)
    if output_format == "parquet":
        _write_parquet(records, args.output, serialize_cols=args.serialize_cols)
    else:
        _write_jsonl(records, args.output)
    print(json.dumps({"input": str(args.input), "output": str(args.output), "target": args.target, "stats": stats}, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
