#!/usr/bin/env python3
"""构造因果 MCQ two-turn 盲选 RL 数据(verl 格式)。

从 1w 因果 MCQ 题集随机抽 N 条(去重 hold-out hard100 防评测泄漏)，转成 verl RL jsonl。
关键: turn-1 prompt 复用 teacher 标注/评测同一套 v4 causal twoturn 构造(mcq_prompts)，
turn-2 选项注入文本放 extra_info.options_prompt，供自定义 blind_mcq_agent agent-loop 在
turn-1 后注入。媒体复用 vl_unified_to_verl._media(lazy video descriptor)。

输出每条 verl 样本:
  data_source / videos / agent_name="blind_mcq_agent"
  prompt = [system(mcq_system_prompt), user(video占位 + build_mcq_part1_prompt)]   # 无选项
  extra_info.options_prompt = build_mcq_part2_prompt(...)                          # turn-2 注入
  reward_model = {"style":"rule", "ground_truth":{"oracle_letter": ..., ...}}
"""
from __future__ import annotations

import argparse
import json
import random
import sys
from pathlib import Path
from types import SimpleNamespace
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from tools.cot_annotation.mcq_prompts import (  # noqa: E402
    build_mcq_part2_prompt,
)
# 复用冷启动 SFT 的 turn-1/turn-2 构造, 保证 RL 起点 prompt 与冷启动终点逐字一致
# (硬编码相机标签 _CAMERA_LABELS + build_mcq_part1_prompt; system 用 helpful assistant 默认)。
from tools.data_pipeline.extract_coldstart_sft_causal import (  # noqa: E402
    build_turn1_human,
    build_turn2_human,
)
from tools.data_pipeline.vl_unified_to_verl import _media, _norm2  # noqa: E402

# 冷启动 SFT 训练时对无 system 的 conversations 注入的默认 system
# (data_qwen/datasets/qwen3vl/data_processor_streaming.py:439/491)。RL 必须复现同一 system。
COLDSTART_SYSTEM = "You are a helpful assistant."


def _frame_paths_from_videos(videos: list[dict[str, Any]], num_frames: int) -> list[list[str]]:
    """从 verl video descriptor 列表派生每相机的 jpg 帧路径(供 rubric judge 看场景)。

    复用 1w/hard100 流水线已物化的 jpg: 每个 video descriptor 的 ``video`` 字段若为
    ``file://.../<cam>/video.mp4``，则同目录下的 ``*.jpg``(00..NN) 即抽好的帧；取末尾 N 帧。
    内部 DAT 描述(``vl_unified_internal``、``video`` 为 dict)无 mp4 路径→该相机返回空列表
    (本数据集已全量物化为 mp4+jpg，不会命中)。
    """
    out: list[list[str]] = []
    for v in videos or []:
        vid = v.get("video") if isinstance(v, dict) else None
        if not isinstance(vid, str) or not vid.startswith("file://"):
            out.append([])
            continue
        mp4_path = Path(vid.removeprefix("file://"))
        jpgs = sorted(mp4_path.parent.glob("*.jpg"), key=lambda p: p.name)
        if num_frames > 0:
            jpgs = jpgs[-num_frames:]
        out.append([str(p) for p in jpgs])
    return out


def traj_fp(r: dict) -> tuple:
    """轨迹数值指纹(his+gt round3)，与 dedup_coldstart_vs_holdout 一致，用于去重 hold-out。"""
    def rd(seq):
        if not isinstance(seq, list):
            return None
        return tuple(tuple(round(float(x), 3) for x in pt) for pt in seq)
    return (rd(r.get("his_trajectory")), rd(r.get("gt_trajectory")))


def convert_record(record: dict[str, Any], index: int, args: argparse.Namespace) -> dict[str, Any] | None:
    mcq = record.get("mcq")
    if not isinstance(mcq, dict) or not mcq.get("option_letters") or not mcq.get("oracle_option_letter"):
        return None
    _images, videos = _media(
        record,
        min_pixels=args.video_min_pixels, max_pixels=args.video_max_pixels,
        video_min_pixels=args.video_min_pixels, video_max_pixels=args.video_max_pixels,
    )
    if not videos:
        return None

    token = str(record.get("token") or record.get("id") or index)
    # turn-1 / turn-2 复用冷启动 SFT 同一构造(build_turn1_human=_CAMERA_LABELS+part1, 无选项盲选;
    # build_turn2_human=part2 揭示选项), 保证与冷启动逐字一致。system 用冷启动默认。
    user_text = build_turn1_human(record)
    prompt = [
        {"role": "system", "content": COLDSTART_SYSTEM},
        {"role": "user", "content": user_text},
    ]
    options_prompt = build_turn2_human(record)
    frame_paths = _frame_paths_from_videos(videos, args.num_frames_per_camera)

    return {
        "data_source": str(record.get("dataset_name") or "causal_mcq"),
        "images": [],
        "videos": videos,
        "agent_name": "blind_mcq_agent",
        "prompt": prompt,
        "reward_model": {
            "style": "rule",
            "ground_truth": {
                "oracle_letter": str(mcq["oracle_option_letter"]),
                "option_letters": list(mcq["option_letters"]),
                "token": token,
            },
        },
        "extra_info": {
            "index": index,
            "token": token,
            "id": str(record.get("id") or token),
            "dataset_name": str(record.get("dataset_name") or ""),
            "options_prompt": options_prompt,
            "oracle_letter": str(mcq["oracle_option_letter"]),
            "option_letters": list(mcq["option_letters"]),
            "velocity_norm": _norm2(record.get("velocity")),
            "cv_gap": (record.get("causal_meta") or {}).get("cv_gap"),
            "frame_paths": frame_paths,
        },
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", required=True)
    ap.add_argument("--holdout", required=True, help="hard100 题集, 轨迹指纹去重防泄漏")
    ap.add_argument("--output", required=True)
    ap.add_argument("--num-samples", type=int, default=5000)
    ap.add_argument("--seed", type=int, default=20260626)
    ap.add_argument("--video-min-pixels", type=int, default=28 * 28 * 64)
    ap.add_argument("--video-max-pixels", type=int, default=28 * 28 * 64)
    ap.add_argument(
        "--num-frames-per-camera",
        type=int,
        default=4,
        help="rubric judge 看的场景帧数/相机(从 mp4 同目录已物化 jpg 末尾取 N)。"
             "默认 4=源每路全部帧(00..03), 3 路×4=12 帧(修复曾默认 3 取末 3 丢 00.jpg 致 9 帧的 bug)。",
    )
    args = ap.parse_args()

    # 1. hold-out 指纹
    H_fp = set()
    with open(args.holdout) as f:
        for ln in f:
            if ln.strip():
                H_fp.add(traj_fp(json.loads(ln)))

    # 2. 读全量, 去重 hold-out
    pool, dropped = [], 0
    with open(args.input) as f:
        for ln in f:
            if not ln.strip():
                continue
            r = json.loads(ln)
            if traj_fp(r) in H_fp:
                dropped += 1
                continue
            pool.append(r)

    # 3. 随机抽 N
    rng = random.Random(args.seed)
    rng.shuffle(pool)
    picked = pool[: args.num_samples]

    # 4. 转 verl
    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    written = skipped = 0
    with out_path.open("w", encoding="utf-8") as f:
        for i, r in enumerate(picked):
            rec = convert_record(r, i, args)
            if rec is None:
                skipped += 1
                continue
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
            written += 1

    print(json.dumps({
        "pool_after_dedup": len(pool), "dropped_holdout": dropped,
        "picked": len(picked), "written": written, "skipped": skipped,
        "output": str(out_path),
    }, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
