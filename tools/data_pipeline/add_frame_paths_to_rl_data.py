#!/usr/bin/env python3
"""给已有因果 MCQ RL jsonl 补 extra_info.frame_paths(供 rubric judge 看场景帧)。

不重跑 build(避免源 video.path 状态歧义破坏现有逐字 prompt/videos/oracle)，直接后处理：
对每条 record 的 ``videos`` 里每个 ``file://.../<cam>/video.mp4``，glob 同目录已物化的
``*.jpg``，取末尾 N 帧，写进 ``extra_info.frame_paths``(与 videos 同序，3 路×N 帧)。
其余字段逐字不变。复用 build_causal_mcq_rl_data._frame_paths_from_videos。
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from tools.data_pipeline.build_causal_mcq_rl_data import _frame_paths_from_videos  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", required=True)
    ap.add_argument("--output", required=True)
    ap.add_argument("--num-frames-per-camera", type=int, default=4,
                    help="每相机取末尾 N 帧(默认 4=源每路全部 00..03, 3 路×4=12 帧; 曾默认 3 丢 00.jpg 致 9 帧)")
    args = ap.parse_args()

    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    total = with_frames = no_frames = 0
    with out_path.open("w", encoding="utf-8") as f:
        for ln in open(args.input, encoding="utf-8"):
            if not ln.strip():
                continue
            r = json.loads(ln)
            ei = r.setdefault("extra_info", {}) if isinstance(r.get("extra_info"), dict) else {}
            fp = _frame_paths_from_videos(r.get("videos") or [], args.num_frames_per_camera)
            ei["frame_paths"] = fp
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
            total += 1
            if any(fp):
                with_frames += 1
            else:
                no_frames += 1

    print(json.dumps({
        "total": total, "with_frames": with_frames, "no_frames": no_frames,
        "num_frames_per_camera": args.num_frames_per_camera, "output": str(out_path),
    }, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
