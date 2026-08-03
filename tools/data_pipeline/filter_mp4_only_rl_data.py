#!/usr/bin/env python3
"""Filter verl-RL jsonl to mp4-only records (drop internal H265 descriptor samples).

开源 RL 数据(causal_mcq_rl_*_frames_rubrics.jsonl)里混了内部 H265 descriptor 视频
(asset_id / cam_id / sample_timestamps, 无 file:// mp4)。verl 的 vision_utils 遇到这类
descriptor 会走 OnlineRemapper 分支, 要求 turbo_data(内部库, 开源版无) -> RuntimeError:
"turbo_data...required for internal VL unified videos"。本工具滤掉这些记录, 只保留所有
video 都是 file:// mp4 的记录, 让开源 RL 链路可离线跑通(无 分布式训练 依赖)。

纯 stdlib(json), 无重依赖; 对所有 causal_mcq_rl_* 系列 jsonl 通用。
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path


def _mp4_url(item: object) -> str | None:
    url = item.get("video") if isinstance(item, dict) else item
    if isinstance(url, dict):
        url = url.get("path") or url.get("video")
    return url if isinstance(url, str) else None


def is_mp4_only(record: dict) -> bool:
    videos = record.get("videos") or []
    if not videos:
        return False
    for v in videos:
        url = _mp4_url(v)
        if not (url and url.startswith("file://")):
            return False
    return True


def main() -> None:
    ap = argparse.ArgumentParser(description="filter verl-RL jsonl to mp4-only records")
    ap.add_argument("--input", required=True, type=Path)
    ap.add_argument("--output", required=True, type=Path)
    args = ap.parse_args()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    kept = skipped = 0
    with args.input.open("r", encoding="utf-8") as f, args.output.open("w", encoding="utf-8") as o:
        for line in f:
            if not line.strip():
                continue
            record = json.loads(line)
            if is_mp4_only(record):
                o.write(line)
                kept += 1
            else:
                skipped += 1
    print(json.dumps({"input": str(args.input), "output": str(args.output),
                      "kept": kept, "skipped": skipped}, ensure_ascii=False))
    if kept == 0:
        print("WARNING: 0 mp4-only records kept", file=sys.stderr)
        sys.exit(1)


if __name__ == "__main__":
    main()
