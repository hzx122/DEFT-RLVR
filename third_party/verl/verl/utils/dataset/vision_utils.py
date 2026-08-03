# Copyright 2024 Bytedance Ltd. and/or its affiliates
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

import contextvars
import os
from collections import OrderedDict
from io import BytesIO
from pathlib import Path
from threading import RLock
from typing import Optional

import numpy as np
import torch
from PIL import Image


VIDEO_PREFIX = os.getenv("VERL_VIDEO_ROOT", "/data/frames-video").rstrip("/") + "/"
VIDEO_MIRROR_PREFIX = os.getenv("VERL_VIDEO_MIRROR_ROOT", "/data/frames-video-mirror").rstrip("/") + "/"
RAWDATA_PREFIX = os.getenv("VERL_RAWDATA_ROOT", "/data/rawdata").rstrip("/") + "/"
_INTERNAL_VIDEO_CACHE_STEP = contextvars.ContextVar("verl_internal_video_cache_step", default=None)
_INTERNAL_VIDEO_CACHE_TRIAL_ID = contextvars.ContextVar("verl_internal_video_cache_trial_id", default=None)
_INTERNAL_VIDEO_CACHE_SCOPE: tuple[str, str] | None = None
_INTERNAL_VIDEO_CACHE: OrderedDict[tuple[str, str, str, str], tuple[Image.Image, ...]] = OrderedDict()
_INTERNAL_VIDEO_CACHE_LOCK = RLock()


def _env_flag_enabled(name: str, default: str = "0") -> bool:
    return os.getenv(name, default).strip().lower() in {"1", "true", "yes", "on"}


def _internal_video_cache_max_items() -> int:
    try:
        return int(os.getenv("VERL_VL_UNIFIED_VIDEO_CACHE_SIZE", "64"))
    except ValueError:
        return 64


def set_internal_video_cache_context(step: int | str | None = None, trial_id: str | None = None) -> None:
    """Set process-local cache scope for internal video decode.

    The cache only turns on when a step is available, so offline dataset
    preprocessing/SFT workers do not keep decoded internal frames indefinitely.
    """
    _INTERNAL_VIDEO_CACHE_STEP.set(None if step is None else str(step))
    _INTERNAL_VIDEO_CACHE_TRIAL_ID.set(None if trial_id is None else str(trial_id))


def clear_internal_video_cache() -> None:
    global _INTERNAL_VIDEO_CACHE_SCOPE
    with _INTERNAL_VIDEO_CACHE_LOCK:
        _INTERNAL_VIDEO_CACHE.clear()
        _INTERNAL_VIDEO_CACHE_SCOPE = None


def get_internal_video_cache_stats() -> dict[str, int | str | None]:
    with _INTERNAL_VIDEO_CACHE_LOCK:
        return {
            "size": len(_INTERNAL_VIDEO_CACHE),
            "max_size": _internal_video_cache_max_items(),
            "scope": None if _INTERNAL_VIDEO_CACHE_SCOPE is None else "::".join(_INTERNAL_VIDEO_CACHE_SCOPE),
        }


def _internal_video_cache_scope() -> tuple[str, str] | None:
    step = _INTERNAL_VIDEO_CACHE_STEP.get()
    if step is None:
        step = os.getenv("VERL_VL_UNIFIED_VIDEO_CACHE_STEP")
    if step is None or _env_flag_enabled("VERL_VL_UNIFIED_VIDEO_CACHE_DISABLE"):
        return None

    trial_id = (
        _INTERNAL_VIDEO_CACHE_TRIAL_ID.get()
        or os.getenv("VERL_VL_UNIFIED_CACHE_TRIAL_ID")
        or os.getenv("VERL_TRIAL_ID")
        or os.getenv("EXPR_NAME")
        or str(os.getpid())
    )
    return str(trial_id), str(step)


def _internal_video_cache_get(key: tuple[str, str, str, str]) -> list[Image.Image] | None:
    global _INTERNAL_VIDEO_CACHE_SCOPE
    scope = key[:2]
    with _INTERNAL_VIDEO_CACHE_LOCK:
        if _INTERNAL_VIDEO_CACHE_SCOPE != scope:
            _INTERNAL_VIDEO_CACHE.clear()
            _INTERNAL_VIDEO_CACHE_SCOPE = scope
        frames = _INTERNAL_VIDEO_CACHE.get(key)
        if frames is None:
            return None
        _INTERNAL_VIDEO_CACHE.move_to_end(key)
        return [frame.copy() for frame in frames]


def _internal_video_cache_put(key: tuple[str, str, str, str], frames: list[Image.Image]) -> None:
    max_items = _internal_video_cache_max_items()
    if max_items <= 0:
        return

    global _INTERNAL_VIDEO_CACHE_SCOPE
    scope = key[:2]
    with _INTERNAL_VIDEO_CACHE_LOCK:
        if _INTERNAL_VIDEO_CACHE_SCOPE != scope:
            _INTERNAL_VIDEO_CACHE.clear()
            _INTERNAL_VIDEO_CACHE_SCOPE = scope
        _INTERNAL_VIDEO_CACHE[key] = tuple(frame.copy() for frame in frames)
        _INTERNAL_VIDEO_CACHE.move_to_end(key)
        while len(_INTERNAL_VIDEO_CACHE) > max_items:
            _INTERNAL_VIDEO_CACHE.popitem(last=False)


def process_image(image: dict | Image.Image, image_patch_size: int = 14) -> Image.Image:
    from qwen_vl_utils import fetch_image

    if isinstance(image, Image.Image):
        return image.convert("RGB")

    if "bytes" in image:
        assert "image" not in image, "Cannot have both `bytes` and `image`"
        image["image"] = Image.open(BytesIO(image["bytes"]))

    try:
        ans = fetch_image(image, image_patch_size=image_patch_size)
    except Exception:
        ans = fetch_image(image)
    return ans


def _candidate_paths(path: str) -> list[str]:
    out: list[str] = []

    def add(candidate: str) -> None:
        if candidate and candidate not in out:
            out.append(candidate)

    add(path)
    if path.startswith("file://"):
        add(path[len("file://") :])
    for candidate in list(out):
        if candidate.startswith(VIDEO_PREFIX):
            add(candidate.replace(VIDEO_PREFIX, VIDEO_MIRROR_PREFIX))
        if "image_4_resize" in candidate:
            add(candidate.replace("image_4_resize", "image_4"))
    for candidate in list(out):
        if candidate.startswith(VIDEO_PREFIX):
            add(candidate.replace(VIDEO_PREFIX, VIDEO_MIRROR_PREFIX))
    return out


def _build_internal_dat_path(asset_id: str, cam_id: str) -> str:
    return (
        f"{VIDEO_PREFIX}{asset_id[:3]}/{asset_id}/"
        f"scam_recalib/frames/image_{cam_id}/H265.dat"
    )


def _build_rawdata_path(asset_id: str) -> str:
    return f"{RAWDATA_PREFIX}{asset_id[:3]}/{asset_id}/"


def _build_stamped_calibration_path(asset_id: str) -> str:
    return (
        f"{VIDEO_MIRROR_PREFIX}{asset_id[:3]}/{asset_id}/"
        "scam_recalib/frames/stamped_calibration"
    )


def _internal_descriptor(video: dict) -> dict | None:
    descriptor = video.get("video")
    if video.get("vl_unified_internal") and isinstance(descriptor, dict):
        return descriptor
    if isinstance(descriptor, dict) and descriptor.get("asset_id") and descriptor.get("sample_timestamps"):
        return descriptor
    return None


def _resolve_internal_dat_path(descriptor: dict) -> str:
    metadata = descriptor.get("metadata") if isinstance(descriptor.get("metadata"), dict) else {}
    raw_path = str(descriptor.get("path") or metadata.get("source_path") or "")
    asset_id = str(descriptor.get("asset_id") or "")
    cam_id = str(descriptor.get("cam_id") or "")
    if not raw_path and asset_id and cam_id:
        raw_path = _build_internal_dat_path(asset_id, cam_id)
    for candidate in _candidate_paths(raw_path):
        if Path(candidate).exists():
            return candidate
    raise FileNotFoundError(f"Cannot resolve internal VL unified H265 path: {raw_path}")


def _internal_descriptor_raw_path(descriptor: dict) -> str:
    metadata = descriptor.get("metadata") if isinstance(descriptor.get("metadata"), dict) else {}
    raw_path = str(descriptor.get("path") or metadata.get("source_path") or "")
    asset_id = str(descriptor.get("asset_id") or "")
    cam_id = str(descriptor.get("cam_id") or "")
    if not raw_path and asset_id and cam_id:
        raw_path = _build_internal_dat_path(asset_id, cam_id)
    return raw_path


def _remapper_dat_name(raw_path: str, cam_id: str) -> tuple[str, str]:
    dat_path = raw_path
    if dat_path.startswith(VIDEO_PREFIX):
        dat_path = dat_path.replace(VIDEO_PREFIX, VIDEO_MIRROR_PREFIX)
    if "image_4_resize" in dat_path:
        dat_path = dat_path.replace("image_4_resize", "image_4")
    if "/video/" in dat_path:
        dat_path = dat_path.replace("/video_", "/image_")
        which_images = Path(dat_path).stem
    else:
        which_images = Path(dat_path).parent.name
    if not which_images.startswith("image_") and cam_id:
        which_images = f"image_{cam_id}"
    pure_camid = which_images.split("_", 1)[1] if "_" in which_images else str(cam_id)
    return pure_camid, which_images


def _decode_internal_video_frames_with_remapper(descriptor: dict, timestamps: list) -> list[Image.Image] | None:
    if _env_flag_enabled("VERL_VL_UNIFIED_DISABLE_REMAPPER"):
        return None

    asset_id = str(descriptor.get("asset_id") or "")
    cam_id = str(descriptor.get("cam_id") or "")
    if not asset_id or not cam_id:
        return None

    rawdata_path = _build_rawdata_path(asset_id)
    if not Path(rawdata_path).exists():
        return None

    try:
        from turbo_data.house.house_remapper import OnlineRemapper
    except Exception as exc:
        raise RuntimeError(
            "turbo_data.house.house_remapper.OnlineRemapper is required for internal "
            "VL unified videos. Run Verl with turbo_data>=0.2.32."
        ) from exc

    pure_camid, which_images = _remapper_dat_name(_internal_descriptor_raw_path(descriptor), cam_id)
    remapper = OnlineRemapper(pure_camid, _build_stamped_calibration_path(asset_id), which_images)
    frames = remapper.get_images(list(timestamps))
    if len(frames) != len(timestamps):
        raise RuntimeError(
            f"Remapper decoded frame count mismatch for {asset_id}/{which_images}: "
            f"expected {len(timestamps)}, got {len(frames)}"
        )
    return _frames_to_rgb_images(frames, f"{asset_id}/{which_images}", bgr=True)


def _frames_to_rgb_images(frames: list, source: str, *, bgr: bool) -> list[Image.Image]:
    images: list[Image.Image] = []
    for frame in frames:
        if isinstance(frame, Image.Image):
            images.append(frame.convert("RGB"))
            continue
        arr = np.asarray(frame)
        if arr.ndim != 3 or arr.shape[2] < 3:
            raise ValueError(f"Unsupported decoded frame shape from {source}: {arr.shape}")
        rgb = arr[:, :, :3].astype(np.uint8, copy=False)
        if bgr:
            rgb = rgb[:, :, ::-1]
        images.append(Image.fromarray(rgb, mode="RGB"))
    return images


def _decode_internal_video_frames(descriptor: dict) -> list[Image.Image]:
    timestamps = descriptor.get("sample_timestamps") or []
    if not timestamps:
        raise ValueError(f"Internal VL unified video has no sample_timestamps: {descriptor}")

    raw_path = _internal_descriptor_raw_path(descriptor)
    cache_scope = _internal_video_cache_scope()
    cache_key = None
    if cache_scope is not None:
        timestamps_key = repr(tuple(str(timestamp) for timestamp in timestamps))
        cache_key = (cache_scope[0], cache_scope[1], raw_path, timestamps_key)
        cached_frames = _internal_video_cache_get(cache_key)
        if cached_frames is not None:
            return cached_frames

    images = _decode_internal_video_frames_with_remapper(descriptor, list(timestamps))
    if images is not None:
        if cache_key is not None:
            _internal_video_cache_put(cache_key, images)
        return images

    dat_path = _resolve_internal_dat_path(descriptor)

    try:
        from turbo_data.codec.decoder.video_decoder import VideoDecoderV2
    except Exception as exc:
        raise RuntimeError(
            "turbo_data is required for internal VL unified H265 videos. "
            "Install turbo_data in the current environment."
        ) from exc

    frames = VideoDecoderV2(dat_path).get_images(list(timestamps))
    if len(frames) != len(timestamps):
        raise RuntimeError(
            f"Decoded frame count mismatch for {dat_path}: expected {len(timestamps)}, got {len(frames)}"
        )

    # turbo_data VideoDecoderV2 returns OpenCV-style BGR frames in this data path.
    images = _frames_to_rgb_images(frames, dat_path, bgr=True)
    if cache_key is not None:
        _internal_video_cache_put(cache_key, images)
    return images


VIDEO_FORMAT_HELP = """Currently, we only support the video formats introduced in qwen2-vl.
Refer to https://github.com/QwenLM/Qwen2.5-VL?tab=readme-ov-file#using---transformers-to-chat.

eg.
{
    "type": "video",
    "video": [
        "file:///path/to/frame1.jpg",
        "file:///path/to/frame2.jpg"
    ]
}

{
    "type": "video",
    "video": "file:///path/to/video.mp4"
}
# Defaults to fps=2, min_frames=4, max_frames=768

{
    "type": "video",
    "video": "file:///path/to/video.mp4",
    "fps": 2,
    "min_frames": 1,
    "max_frames": 32
}
"""


def process_video(
    video: dict,
    image_patch_size: int = 14,
    nframes: Optional[int] = None,
    fps: Optional[float] = None,
    fps_min_frames: Optional[int] = None,
    fps_max_frames: Optional[int] = None,
    return_video_sample_fps: bool = False,
    return_video_metadata: bool = False,
) -> torch.Tensor:
    """Converts a video dict into a [n_frames, 3, H, W] tensor

    Add video sample FPS in a future MR
    """
    from qwen_vl_utils import fetch_video

    if not isinstance(video, dict) or "video" not in video:
        raise NotImplementedError(VIDEO_FORMAT_HELP)
    assert nframes is None or fps is None, "Can't use both `nframes` or `fps`"

    # Shallow copy... since we might want to add some keys
    video = dict(video)
    descriptor = _internal_descriptor(video)
    if descriptor is not None:
        video["video"] = _decode_internal_video_frames(descriptor)
        video.pop("vl_unified_internal", None)

    contains_sampling_rules = "nframes" in video or "fps" in video
    if not contains_sampling_rules:
        if nframes is not None:
            video["nframes"] = nframes
        elif fps is not None:
            video["fps"] = fps
            if fps_min_frames is not None:
                video["min_frames"] = fps_min_frames
            if fps_max_frames is not None:
                video["max_frames"] = fps_max_frames

    return fetch_video(
        video,
        image_patch_size=image_patch_size,
        return_video_sample_fps=return_video_sample_fps,
        return_video_metadata=return_video_metadata,
    )


def process_multi_modal_inputs_for_minicpmo(input_ids, attention_mask, position_ids, cu_seqlens, multi_modal_inputs):
    # Adjust image bounds based on left padding and cumulative sequence lengths
    # This is necessary for MiniCPM-o's vision-language alignment
    left_padding_length = torch.argmax(attention_mask, dim=1)
    image_bounds = []
    for i in range(len(multi_modal_inputs["image_bound"])):
        image_bound = (
            multi_modal_inputs["image_bound"][i].to(left_padding_length.device) - left_padding_length[i] + cu_seqlens[i]
        )
        image_bounds.append(image_bound)

    # Flatten pixel values list for MiniCPM-o processing
    pixel_values = []
    for i in range(len(multi_modal_inputs["pixel_values"])):
        pixel_values.extend([p for p in multi_modal_inputs["pixel_values"][i]])

    multi_modal_inputs["pixel_values"] = [pixel_values]
    multi_modal_inputs["image_bound"] = [torch.vstack(image_bounds)]
    multi_modal_inputs["tgt_sizes"] = [torch.vstack(multi_modal_inputs["tgt_sizes"])]
    multi_modal_inputs["input_ids"] = input_ids
    multi_modal_inputs["attention_mask"] = attention_mask
    multi_modal_inputs["position_ids"] = position_ids
    return {"data": multi_modal_inputs}
