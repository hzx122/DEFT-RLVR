#!/usr/bin/env python3
"""CoT 标注工具函数模块(供 annotate_vllm_mcq / annotate_vllm_general_397b 复用)。

本模块原为"从内部 H265.dat 解码帧 -> vLLM CoT 标注"的入口; 开源版已移除 H265 生产链路
(decode_video_item / resolve_dat_path / built_dat_path / video_item_path / candidate_paths / save_frame
的 H265 调用、parse_args 与 main 入口, 均依赖内部 H265 codec)。现仅保留被其他标注脚本 import
的纯工具函数(image_to_data_uri / call_vllm / iter_jsonl / action_instruction / state_text /
build_messages 等) + collect_camera_frames(改为从标准 video.mp4 抽帧, 用 decord, 不再依赖内部 codec)。
开源数据已物化为标准 video.mp4 + file:// URI, verl 与本模块均用标准方式读取。
"""

from __future__ import annotations

import argparse
import base64
import json
import os
import re
import shutil
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path = [item for item in sys.path if item != str(REPO_ROOT)]
sys.path.insert(0, str(REPO_ROOT))

from dataset_utils.preprocessing.cot_prompts import get_cot_reasoning_prompt
from tools.cot_annotation.parsing import normalize_annotation, parse_annotation
from tools.cot_annotation.sample_utils import append_jsonl
from tools.cot_annotation.templates import format_cot


SYSTEM_PROMPT = "As a professional driver, how do you drive in the following scenario."
PROMPT_VERSION = "autovla_paper_vllm_gt_action_hint_v1"

DEFAULT_CAMERA_LABELS = {
    "4_resize": "front wide camera",
    "4": "front camera",
    "2": "left fisheye camera",
    "7": "right fisheye camera",
}


def safe_name(value: str) -> str:
    value = value.strip() or "sample"
    return re.sub(r"[^A-Za-z0-9_.-]+", "_", value)[:160]


def save_frame(frame: Any, path: Path, color_space: str, image_format: str, jpeg_quality: int) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if isinstance(frame, Image.Image):
        image = frame.convert("RGB")
    else:
        arr = np.asarray(frame)
        if arr.ndim != 3 or arr.shape[2] < 3:
            raise ValueError(f"Unsupported decoded frame shape: {arr.shape}")
        arr = arr[:, :, :3].astype(np.uint8, copy=False)
        if color_space == "bgr":
            arr = arr[:, :, ::-1]
        image = Image.fromarray(arr, mode="RGB")
    if image_format == "jpeg":
        image.save(path, format="JPEG", quality=jpeg_quality)
    else:
        image.save(path, format="PNG")


def decode_mp4_to_frames(
    mp4_path: str,
    cache_dir: Path,
    token: str,
    video_idx: int,
    max_frames: int,
    color_space: str = "rgb",
    image_format: str = "jpeg",
    jpeg_quality: int = 90,
) -> list[str]:
    """从标准 video.mp4 抽帧到 cache_dir(替代原 H265 decode_video_item, 用 decord)。

    均匀采样最多 max_frames 帧; 已物化则复用缓存。decord 为开源标准 mp4 解码库, 无内部依赖。
    """
    import decord  # 开源标准 mp4 解码, 替代内部 H265 codec
    suffix = ".jpg" if image_format == "jpeg" else ".png"
    cam_id = safe_name(str(video_idx))
    token_dir = cache_dir / safe_name(token) / f"{video_idx:02d}_{cam_id}"
    n_target = max_frames if max_frames > 0 else 0
    frame_paths = [token_dir / f"{i:02d}{suffix}" for i in range(n_target or 1)]
    if n_target and all(p.exists() for p in frame_paths):
        return [str(p) for p in frame_paths]
    vr = decord.VideoReader(mp4_path)
    n = len(vr)
    if n_target and n > n_target:
        idxs = np.linspace(0, n - 1, n_target).astype(int)
    else:
        idxs = list(range(n))
    frame_paths = [token_dir / f"{i:02d}{suffix}" for i in range(len(idxs))]
    if all(p.exists() for p in frame_paths):
        return [str(p) for p in frame_paths]
    frames = vr.get_batch(idxs).asnumpy()  # (T, H, W, 3), RGB
    for i, frame in enumerate(frames):
        save_frame(frame, frame_paths[i], color_space=color_space, image_format=image_format, jpeg_quality=jpeg_quality)
    return [str(p) for p in frame_paths]


def camera_label(item: dict[str, Any], idx: int) -> str:
    cam_id = str(item.get("cam_id") or "")
    if cam_id in DEFAULT_CAMERA_LABELS:
        return DEFAULT_CAMERA_LABELS[cam_id]
    metadata = item.get("metadata") if isinstance(item.get("metadata"), dict) else {}
    return str(metadata.get("camera_name") or f"camera {idx + 1}")


def collect_camera_frames(record: dict[str, Any], cache_dir: Path, args: argparse.Namespace) -> list[dict[str, Any]]:
    # Prefer already materialized AutoVLA-style paths when present.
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
                    "paths": list(paths)[-args.max_frames_per_camera :] if args.max_frames_per_camera > 0 else list(paths),
                    "source": key,
                }
            )
    if materialized:
        return materialized

    videos = record.get("videos") or record.get("video") or []
    if not isinstance(videos, list):
        videos = [videos]
    out = []
    token = str(record.get("token") or record.get("id") or "sample")
    for idx, item in enumerate(videos):
        # 开源版: item 形如 {"video": "file://...mp4", ...} 或 str(file://...mp4); 不再有 H265 descriptor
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
            max_frames=args.max_frames_per_camera,
            color_space=args.frame_color_space,
            image_format=args.image_format,
            jpeg_quality=args.jpeg_quality,
        )
        out.append({"label": camera_label(item, idx) if isinstance(item, dict) else f"camera {idx + 1}",
                    "paths": paths, "source": item.get("cam_id", idx) if isinstance(item, dict) else idx})
    return out


def image_to_data_uri(path: str) -> str:
    suffix = Path(path).suffix.lower().lstrip(".") or "jpeg"
    mime = "jpeg" if suffix in {"jpg", "jpeg"} else suffix
    with open(path, "rb") as f:
        payload = base64.b64encode(f.read()).decode("ascii")
    return f"data:image/{mime};base64,{payload}"


def xy_points(value: Any) -> np.ndarray:
    arr = np.asarray(value or [], dtype=np.float32)
    if arr.ndim != 2 or arr.shape[0] == 0 or arr.shape[1] < 2:
        return np.zeros((0, 2), dtype=np.float32)
    return arr[:, :2]


def action_instruction(points_xy: np.ndarray, interval_s: float = 0.5) -> str:
    if len(points_xy) == 0:
        return "unknown"
    if len(points_xy) == 1:
        diffs = np.zeros((1, 2), dtype=np.float32)
    else:
        diffs = np.diff(points_xy, axis=0) / interval_s
        diffs = np.concatenate([diffs, diffs[-1:]], axis=0)

    constant_eps = 0.8
    stop_eps = 0.3
    velos = np.linalg.norm(diffs, axis=1)
    cur_velo = float(velos[0])
    end_velo = float(velos[-1])

    if cur_velo < stop_eps and end_velo < stop_eps:
        speed_meta = "stop"
    elif end_velo < stop_eps:
        speed_meta = "a deceleration to zero"
    elif abs(end_velo - cur_velo) < constant_eps:
        speed_meta = "a constant speed"
    elif end_velo > cur_velo:
        speed_meta = "a quick acceleration" if end_velo > 2 * max(cur_velo, 1e-6) else "an acceleration"
    else:
        speed_meta = "a quick deceleration" if cur_velo > 2 * max(end_velo, 1e-6) else "a deceleration"

    if speed_meta == "stop":
        return "STOP"

    forward_th = 2.0
    lane_changing_th = 4.0
    final_lat = float(points_xy[-1, 1])
    if np.all(np.abs(points_xy[:, 1]) < forward_th):
        behavior_meta = "move forward"
    elif final_lat > 0:
        behavior_meta = "turn left" if abs(final_lat) > lane_changing_th else "change lane to left"
    elif final_lat < 0:
        behavior_meta = "turn right" if abs(final_lat) > lane_changing_th else "change lane to right"
    else:
        behavior_meta = "move forward"
    return f"{behavior_meta} with {speed_meta}"


def state_text(record: dict[str, Any]) -> str:
    velocity = record.get("velocity") or [0.0, 0.0]
    acceleration = record.get("acceleration") or [0.0, 0.0]
    instruction = record.get("instruction") or "unknown"
    history_xy = xy_points(record.get("his_trajectory"))
    history_action = action_instruction(history_xy) if len(history_xy) else "unknown"
    return (
        f"The ego vehicle behavior in the recent history is **{history_action}**. "
        f"The ego vehicle's current velocity is {float(velocity[0]):.3f} m/s at x-direction "
        f"and {float(velocity[1]):.3f} m/s at y-direction. "
        f"The ego vehicle's current acceleration is {float(acceleration[0]):.3f} m/s^2 at x-direction "
        f"and {float(acceleration[1]):.3f} m/s^2 at y-direction. "
        f"The current driving command instruction of ego vehicle is: {instruction}, indicating the intended route direction. "
        "Note that the left and right driving commands cover turns, lane changes and sharp curves driving behavior."
    )


def build_prompt(record: dict[str, Any]) -> tuple[str, str]:
    gt_xy = xy_points(record.get("gt_trajectory") or record.get("future_trajectory"))
    future_action = action_instruction(gt_xy)
    autovla_prompt = get_cot_reasoning_prompt(future_action)["text"]
    prompt = (
        "Four cameras or camera streams are mounted on the vehicle to perceive the surrounding environment. "
        "For this sample, use the provided forward-facing multi-view image sequence, ordered from oldest to newest.\n\n"
        f"{state_text(record)}\n\n"
        f"{autovla_prompt}\n\n"
        "Return strict JSON with exactly these keys: scene_description, critical_object_description, "
        "reasoning_on_intent, best_driving_action. Do not include markdown fences. "
        "Keep the reasoning visually grounded and consistent with the hinted best driving action."
    )
    return prompt, future_action


def build_messages(record: dict[str, Any], cameras: list[dict[str, Any]]) -> tuple[list[dict[str, Any]], str]:
    prompt, future_action = build_prompt(record)
    content: list[dict[str, Any]] = []
    for idx, camera in enumerate(cameras):
        content.append(
            {
                "type": "text",
                "text": f"Camera stream {idx + 1}: {camera['label']}; frames are ordered from oldest to newest.",
            }
        )
        for path in camera["paths"]:
            content.append({"type": "image_url", "image_url": {"url": image_to_data_uri(path)}})
    content.append({"type": "text", "text": prompt})
    return [{"role": "system", "content": SYSTEM_PROMPT}, {"role": "user", "content": content}], future_action


def parse_annotation_loose(text: str) -> dict[str, Any]:
    try:
        return parse_annotation(text)
    except Exception:
        pass

    labels = [
        ("scene_description", r"(?:Q\s*\()?\s*Scene Description\s*\)?\s*:"),
        ("critical_object_description", r"(?:Q\s*\()?\s*Critical Object Description\s*\)?\s*:"),
        ("reasoning_on_intent", r"(?:Q\s*\()?\s*Reasoning on Intent\s*\)?\s*:"),
        ("best_driving_action", r"(?:Q\s*\()?\s*Best Driving Action\s*\)?\s*:"),
    ]
    matches = []
    for key, pattern in labels:
        match = re.search(pattern, text, flags=re.IGNORECASE)
        if match:
            matches.append((match.start(), match.end(), key))
    matches.sort()
    if not matches:
        raise ValueError("model output does not contain JSON or recognizable CoT sections")

    parsed: dict[str, str] = {}
    for idx, (_start, end, key) in enumerate(matches):
        next_start = matches[idx + 1][0] if idx + 1 < len(matches) else len(text)
        parsed[key] = text[end:next_start].strip().strip('"')
    return normalize_annotation(parsed)


def dry_run_text(record: dict[str, Any], future_action: str) -> str:
    payload = {
        "scene_description": "Dry-run placeholder scene description.",
        "critical_object_description": "Dry-run placeholder critical object description.",
        "reasoning_on_intent": "Dry-run placeholder reasoning aligned with ego state and visible context.",
        "best_driving_action": future_action,
    }
    return json.dumps(payload)


def call_vllm(client: Any, args: argparse.Namespace, messages: list[dict[str, Any]]) -> str:
    extra_body = {}
    if args.top_k is not None:
        extra_body["top_k"] = args.top_k
    # 可选额外 extra_body（如 chat_template_kwargs={"enable_thinking": False} 关 think）。
    # 旧调用方不设此属性 → getattr 返回 None → 无影响（向后兼容）。
    if getattr(args, "extra_body_extra", None):
        extra_body.update(args.extra_body_extra)
    last_exc: Exception | None = None
    for attempt in range(args.retries + 1):
        try:
            kwargs = {
                "model": args.model,
                "messages": messages,
                "temperature": args.temperature,
                "top_p": args.top_p,
                "max_tokens": args.max_tokens,
            }
            if extra_body:
                kwargs["extra_body"] = extra_body
            response = client.chat.completions.create(**kwargs)
            return response.choices[0].message.content or ""
        except Exception as exc:
            last_exc = exc
            if attempt < args.retries:
                time.sleep(args.retry_sleep * (attempt + 1))
    raise RuntimeError(f"vLLM request failed after {args.retries + 1} attempts: {last_exc}")


def iter_jsonl(path: Path):
    with path.open("r", encoding="utf-8") as f:
        for line_idx, line in enumerate(f):
            if line.strip():
                yield line_idx, json.loads(line)

