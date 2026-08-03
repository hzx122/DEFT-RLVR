#!/usr/bin/env python3
"""两轮 direct distill teacher rollout 标注器(开源 mp4 数据用)。

蒸馏链路的一环: 把 shipped 两轮 RL 数据喂给 397B teacher, 让 teacher 产出
Part1(场景因果规划 → HIGH_LEVEL_DECISION) + Part2(候选选项匹配 → FINAL_CHOICE) 两段
CoT, 作为 verl SFT 的 assistant 目标。与 参考实现 verl-SFT 链路里
extract_coldstart_sft_causal 的两轮结构逐字一致(Part1/Part2 文本本是同一套
mcq_prompts 渲染的, shipped RL 数据已保留渲染好的文本)。

输入: shipped 两轮 RL jsonl(causal_mcq_rl_*_frames_rubrics), 每条:
  - prompt = [system, user]  其中 user.content = Part1 规划指令
    (含 <video>×3 占位 + 场景/ego 状态 + HIGH_LEVEL_DECISION footer, 无候选选项)
  - extra_info.options_prompt = Part2 候选选项(Option A/B/... + waypoint xy)
  - extra_info.oracle_letter / option_letters
  - videos = [{video: file://...mp4, fps, min_pixels, max_pixels}, x3 相机]

每条两轮调 397B teacher:
  Turn1 messages = [system(SYSTEM_PROMPT), user(Part1 content, 每个 <video>→该相机帧 data-URI)]
    → part1_raw_text
  Turn2 messages = Turn1 + [assistant(part1_raw_text), user(options_prompt 纯文本, 无图)]
    → part2_raw_text
输出: 原 record 追加:
  - distill_annotation.raw_text        = part1 + "\n\n=== PART 2 ===\n" + part2
  - distill_annotation.part1_raw_text  / part2_raw_text
  - distill_annotation.final_choice    (从 part2 末行 FINAL_CHOICE 解析, 解析失败 None)
  - distill_annotation.correct          (final_choice == oracle_letter; 无 oracle 则 None)
  - annotation_meta                    (model/temp/top_p/max_tokens/source_path)

零影响: 全新文件。只 import annotate_vllm_unified 的纯工具(image_to_data_uri/call_vllm/
iter_jsonl) 与 vl_unified_to_verl.SYSTEM_PROMPT; mp4 抽帧自带(decord), 不依赖 参考实现
annotate_vllm_unified 的 H265 collect_camera_frames(那条读不了标准 mp4)。
"""
from __future__ import annotations

import argparse
import json
import re
import sys
import time
from pathlib import Path
from types import SimpleNamespace
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from tools.cot_annotation.annotate_vllm_unified import (  # noqa: E402
    call_vllm,
    image_to_data_uri,
    iter_jsonl,
)
from tools.data_pipeline.vl_unified_to_verl import SYSTEM_PROMPT  # noqa: E402

_VIDEO_TAG = "<video>"
_FINAL_CHOICE_RE = re.compile(r"FINAL_CHOICE\s*[:：]\s*\*?\*?\s*\(?([A-Za-z])\)?", re.IGNORECASE)


def _safe_name(name: str) -> str:
    return re.sub(r"[^A-Za-z0-9_.-]+", "-", str(name)).strip("-") or "sample"


def decode_mp4_to_frames(
    mp4_path: str,
    cache_dir: Path,
    token: str,
    video_idx: int,
    max_frames: int = 4,
    color_space: str = "rgb",
    image_format: str = "jpeg",
    jpeg_quality: int = 90,
) -> list[str]:
    """从标准 video.mp4 均匀抽帧到 cache_dir(decord, 开源标准, 无内部依赖)。

    逐字对齐 DEFT-RLVR-open annotate_vllm_unified.decode_mp4_to_frames: 已物化则复用,
    否则 decord 均匀采样最多 max_frames 帧, save_frame 落盘。
    """
    import decord  # 开源标准 mp4 解码

    suffix = ".jpg" if image_format == "jpeg" else f".{image_format}"
    token_dir = cache_dir / _safe_name(token)
    token_dir.mkdir(parents=True, exist_ok=True)
    n_target = max_frames if max_frames > 0 else 0
    frame_paths = [token_dir / f"cam{video_idx}_{i:02d}{suffix}" for i in range(n_target or 1)]
    if n_target and all(p.exists() for p in frame_paths):
        return [str(p) for p in frame_paths]
    vr = decord.VideoReader(mp4_path)
    n = len(vr)
    if n_target and n > n_target:
        import numpy as np

        idxs = np.linspace(0, n - 1, n_target).astype(int)
    else:
        idxs = list(range(n))
    frame_paths = [token_dir / f"cam{video_idx}_{i:02d}{suffix}" for i in range(len(idxs))]
    if all(p.exists() for p in frame_paths):
        return [str(p) for p in frame_paths]
    frames = vr.get_batch(idxs).asnumpy()  # (T, H, W, 3), RGB
    # 复用 annotate_vllm_unified.save_frame 逻辑(同款 BGR/RGB + 格式 + quality)
    from tools.cot_annotation.annotate_vllm_unified import save_frame

    for i, frame in enumerate(frames):
        save_frame(frame, frame_paths[i], color_space=color_space, image_format=image_format, jpeg_quality=jpeg_quality)
    return [str(p) for p in frame_paths]


def collect_mp4_camera_frames(record: dict[str, Any], cache_dir: Path, frame_args: SimpleNamespace) -> list[dict[str, Any]]:
    """从 record["videos"] 的 mp4 抽帧, 返回 [{label, paths, source}, ...]。

    逐字对齐 DEFT-RLVR-open annotate_vllm_unified.collect_camera_frames 的 mp4 分支
    (开源版只读标准 mp4, 不再有 H265 descriptor)。frame_paths 等已物化路径优先用。
    """
    # 优先已物化的 per-camera jpg(若 record 带 front_camera_paths 等)
    camera_keys = [
        ("front_camera_paths", "front camera"),
        ("front_left_camera_paths", "front-left camera"),
        ("front_right_camera_paths", "front-right camera"),
    ]
    materialized = []
    for key, label in camera_keys:
        paths = record.get(key) or []
        if paths:
            materialized.append(
                {
                    "label": label,
                    "paths": list(paths)[-frame_args.max_frames_per_camera:] if frame_args.max_frames_per_camera > 0 else list(paths),
                    "source": key,
                }
            )
    if materialized:
        return materialized

    videos = record.get("videos") or record.get("video") or []
    if not isinstance(videos, list):
        videos = [videos]
    out = []
    token = str(record.get("extra_info", {}).get("token") or record.get("token") or record.get("id") or "sample")
    for idx, item in enumerate(videos):
        mp4_url = item.get("video") if isinstance(item, dict) else item
        if isinstance(mp4_url, dict):
            mp4_url = mp4_url.get("path") or mp4_url.get("video")
        if not isinstance(mp4_url, str) or not mp4_url:
            continue
        mp4_path = mp4_url[7:] if mp4_url.startswith("file://") else mp4_url
        paths = decode_mp4_to_frames(
            mp4_path=mp4_path,
            cache_dir=cache_dir,
            token=token,
            video_idx=idx,
            max_frames=frame_args.max_frames_per_camera,
            color_space=frame_args.frame_color_space,
            image_format=frame_args.image_format,
            jpeg_quality=frame_args.jpeg_quality,
        )
        out.append({"label": f"camera {idx + 1}", "paths": paths, "source": idx})
    return out


def build_user_content(user_text: str, frame_paths_per_cam: list[list[str]]) -> list[dict[str, Any]]:
    """把 user_text 按 <video> 切段, 第 i 个占位替换为第 i 相机的帧 data-URI(interleaved)。"""
    parts = user_text.split(_VIDEO_TAG)
    n_tags = len(parts) - 1
    if len(frame_paths_per_cam) < n_tags:
        raise ValueError(
            f"<video> tags={n_tags} > cameras with frames={len(frame_paths_per_cam)}; "
            "frame_paths 与 prompt 占位数不匹配"
        )
    content: list[dict[str, Any]] = []
    for i, seg in enumerate(parts):
        if seg:
            content.append({"type": "text", "text": seg})
        if i < n_tags:
            for jp in frame_paths_per_cam[i]:
                content.append({"type": "image_url", "image_url": {"url": image_to_data_uri(jp)}})
    return content


def parse_final_choice(text: str) -> str | None:
    if not text:
        return None
    matches = list(_FINAL_CHOICE_RE.finditer(text))
    if not matches:
        return None
    letter = matches[-1].group(1).strip().upper()
    return letter if letter.isalpha() else None


def build_turn1_messages(record: dict[str, Any], cache_dir: Path, frame_args: SimpleNamespace) -> list[dict[str, Any]]:
    """Turn1 = [system(SYSTEM_PROMPT), user(Part1 content, <video>→帧 data-URI)]。"""
    prompt = record.get("prompt") or []
    if not isinstance(prompt, list) or len(prompt) < 2:
        raise ValueError("record.prompt must be [system, user] chat list")
    user_msg = prompt[1]
    user_text = user_msg.get("content") if isinstance(user_msg, dict) else ""
    if not isinstance(user_text, str) or _VIDEO_TAG not in user_text:
        raise ValueError("record.prompt[1].content must be a str containing <video> placeholders")

    cameras = collect_mp4_camera_frames(record, cache_dir, frame_args)
    frame_paths_per_cam = [c.get("paths") or [] for c in cameras]
    if not any(frame_paths_per_cam):
        raise ValueError("no camera frames resolved: record needs videos(video.mp4) or front_camera_paths")

    content = build_user_content(user_text, frame_paths_per_cam)
    return [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": content},
    ]


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(description="two-turn direct distill teacher rollout (397B, mp4)")
    ap.add_argument("--input", required=True, help="shipped 两轮 RL jsonl (causal_mcq_rl_*_frames_rubrics)")
    ap.add_argument("--output-dir", required=True)
    ap.add_argument("--base-url", required=True)
    ap.add_argument("--model", required=True)
    ap.add_argument("--api-key", default="EMPTY")
    ap.add_argument("--temperature", type=float, default=1.0)
    ap.add_argument("--top-p", type=float, default=0.95)
    ap.add_argument("--max-tokens", type=int, default=8192)
    ap.add_argument("--shard-index", type=int, default=0)
    ap.add_argument("--num-shards", type=int, default=1)
    ap.add_argument("--limit", type=int, default=0, help="每分片最多标注 N 条 (0=全量)")
    ap.add_argument("--retries", type=int, default=3)
    ap.add_argument("--retry-sleep", type=float, default=2.0)
    ap.add_argument("--request-timeout", type=float, default=600.0)
    ap.add_argument("--frame-cache-dir", default=None, help="mp4 抽帧 jpg 缓存目录(默认 output_dir/frame_cache)")
    ap.add_argument("--max-frames-per-camera", type=int, default=4)
    ap.add_argument("--frame-color-space", choices=["rgb", "bgr"], default="rgb")
    ap.add_argument("--image-format", choices=["jpeg", "png"], default="jpeg")
    ap.add_argument("--jpeg-quality", type=int, default=90)
    ap.add_argument("--resume", action="store_true", help="续写: 跳过本分片已完成 token")
    ap.add_argument("--dry-run", action="store_true", help="不调 vLLM, raw_text 置占位, 验证 IO")
    return ap.parse_args()


def main() -> None:
    args = parse_args()
    if args.num_shards < 1 or not (0 <= args.shard_index < args.num_shards):
        raise ValueError(f"invalid shard config num_shards={args.num_shards} shard_index={args.shard_index}")
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    cache_dir = Path(args.frame_cache_dir) if args.frame_cache_dir else output_dir / "frame_cache"
    cache_dir.mkdir(parents=True, exist_ok=True)
    frame_args = SimpleNamespace(
        max_frames_per_camera=args.max_frames_per_camera,
        frame_color_space=args.frame_color_space,
        image_format=args.image_format,
        jpeg_quality=args.jpeg_quality,
    )
    margs = SimpleNamespace(
        model=args.model, temperature=args.temperature, top_p=args.top_p,
        max_tokens=args.max_tokens, top_k=None, extra_body_extra=None,
        retries=args.retries, retry_sleep=args.retry_sleep,
    )
    sharded = args.num_shards > 1
    suffix = f"_shard{args.shard_index:03d}of{args.num_shards:03d}" if sharded else ""
    annotated_path = output_dir / f"annotated_distill_twoturn{suffix}.jsonl"
    errors_path = output_dir / f"errors{suffix}.jsonl"

    done_tokens: set[str] = set()
    if args.resume and annotated_path.exists():
        for _li, rec in iter_jsonl(annotated_path):
            tok = str(rec.get("extra_info", {}).get("token") or rec.get("token") or rec.get("id") or "")
            if tok:
                done_tokens.add(tok)
        print(f"[resume] {len(done_tokens)} done tokens in {annotated_path}", flush=True)

    client = None
    if not args.dry_run:
        from openai import OpenAI

        client = OpenAI(api_key=args.api_key, base_url=args.base_url, timeout=args.request_timeout)

    ok = attempted = errs = 0
    annotated_mode = "a" if (args.resume and annotated_path.exists()) else "w"
    with annotated_path.open(annotated_mode, encoding="utf-8") as af, errors_path.open("a", encoding="utf-8") as ef:
        for line_idx, record in iter_jsonl(Path(args.input)):
            if line_idx % args.num_shards != args.shard_index:
                continue
            if args.limit and attempted >= args.limit:
                break
            ei = record.get("extra_info", {}) or {}
            token = str(ei.get("token") or record.get("token") or record.get("id") or line_idx)
            if token in done_tokens:
                continue
            attempted += 1
            try:
                options_prompt = ei.get("options_prompt") or ""
                if not options_prompt:
                    raise ValueError("record.extra_info.options_prompt missing/empty (Part2 candidates)")
                t1_messages = build_turn1_messages(record, cache_dir, frame_args)

                if args.dry_run:
                    part1 = "<dry-run Part1 plan>\nHIGH_LEVEL_DECISION: go straight"
                    part2 = 'FINAL_CHOICE: A\n{"chosen_option":"A","chosen_reason":"dry-run"}'
                else:
                    part1 = call_vllm(client, margs, t1_messages)
                    t2_messages = t1_messages + [
                        {"role": "assistant", "content": part1},
                        {"role": "user", "content": options_prompt},
                    ]
                    part2 = call_vllm(client, margs, t2_messages)

                raw_text = f"{part1}\n\n=== PART 2 — OPTION MATCH ===\n{part2}"
                choice = parse_final_choice(part2)
                oracle = str(ei.get("oracle_letter") or "").strip().upper()
                correct = (choice is not None and choice == oracle) if oracle else None

                out = dict(record)
                out["distill_annotation"] = {
                    "part1_raw_text": part1,
                    "part2_raw_text": part2,
                    "raw_text": raw_text,
                    "final_choice": choice,
                    "correct": correct,
                }
                out["annotation_meta"] = {
                    "mode": "distill_twoturn",
                    "backend": "dry_run" if args.dry_run else "vllm_openai_compatible",
                    "model": args.model,
                    "temperature": args.temperature,
                    "top_p": args.top_p,
                    "max_tokens": args.max_tokens,
                    "source_path": f"{args.input}:{line_idx}",
                }
                af.write(json.dumps(out, ensure_ascii=False) + "\n")
                af.flush()
                ok += 1
                if ok % 5 == 0:
                    print(f"[progress] shard{args.shard_index} ok={ok} attempted={attempted} errs={errs}", flush=True)
            except Exception as exc:
                errs += 1
                ef.write(json.dumps({"token": token, "line_idx": line_idx, "error": str(exc)}, ensure_ascii=False) + "\n")
                ef.flush()
                print(f"[error] token={token} line={line_idx}: {exc}", flush=True)
                time.sleep(0.2)

    print(json.dumps({
        "shard_index": args.shard_index, "num_shards": args.num_shards,
        "attempted": attempted, "ok": ok, "errs": errs,
        "annotated": str(annotated_path),
    }, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
