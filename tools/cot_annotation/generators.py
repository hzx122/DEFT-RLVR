from __future__ import annotations

import base64
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Protocol

from tools.cot_annotation.sample_utils import select_camera_paths
from tools.cot_annotation.templates import SYSTEM_PROMPT


class Generator(Protocol):
    name: str

    def generate(self, sample: dict[str, Any], prompt: str) -> str:
        ...


@dataclass
class GeneratorConfig:
    backend: str
    model: str | None = None
    model_path: str | None = None
    base_url: str | None = None
    api_key: str | None = None
    api_key_env: str | None = None
    temperature: float = 0.0
    max_new_tokens: int = 1024
    max_frames_per_camera: int = 4
    camera_keys: list[str] | None = None
    trust_remote_code: bool = True
    dtype: str = "bfloat16"


def _image_to_data_uri(path: str) -> str:
    suffix = Path(path).suffix.lower().lstrip(".") or "jpeg"
    mime = "jpeg" if suffix in {"jpg", "jpeg"} else suffix
    with open(path, "rb") as f:
        payload = base64.b64encode(f.read()).decode("ascii")
    return f"data:image/{mime};base64,{payload}"


def qwen_messages(sample: dict[str, Any], prompt: str, cfg: GeneratorConfig) -> list[dict[str, Any]]:
    content: list[dict[str, Any]] = []
    for key, paths in select_camera_paths(sample, cfg.camera_keys, cfg.max_frames_per_camera).items():
        content.append({"type": "text", "text": f"{key} video, ordered from oldest to newest."})
        content.append(
            {
                "type": "video",
                "video": [f"file://{path}" for path in paths],
                "sample_fps": 2.0,
                "min_pixels": 28 * 28 * 128,
                "max_pixels": 28 * 28 * 128,
            }
        )
    content.append({"type": "text", "text": prompt})
    return [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": content},
    ]


def openai_messages(sample: dict[str, Any], prompt: str, cfg: GeneratorConfig) -> list[dict[str, Any]]:
    content: list[dict[str, Any]] = [{"type": "text", "text": prompt}]
    for key, paths in select_camera_paths(sample, cfg.camera_keys, cfg.max_frames_per_camera).items():
        content.append({"type": "text", "text": f"{key} frames, oldest to newest."})
        for path in paths:
            content.append({"type": "image_url", "image_url": {"url": _image_to_data_uri(path)}})
    return [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": content},
    ]


class DryRunGenerator:
    name = "dry_run"

    def generate(self, sample: dict[str, Any], prompt: str) -> str:
        trajectory = sample.get("gt_trajectory") or [[float(i + 1), 0.0, 0.0] for i in range(10)]
        include_traj = "best_driving_action, trajectory" in prompt.lower()
        payload: dict[str, Any] = {
            "scene_description": "Dry-run placeholder scene description.",
            "critical_object_description": "Dry-run placeholder critical object description.",
            "reasoning_on_intent": "Dry-run placeholder intent reasoning.",
            "best_driving_action": "move forward with maintain constant speed",
        }
        if include_traj:
            payload["trajectory"] = trajectory[:10]
        import json

        return json.dumps(payload)


class HFQwenVLGenerator:
    name = "hf_qwen"

    def __init__(self, cfg: GeneratorConfig):
        import torch
        from transformers import AutoModelForImageTextToText, AutoProcessor

        from qwen_vl_utils import process_vision_info

        self.cfg = cfg
        self.torch = torch
        self.process_vision_info = process_vision_info
        model_path = cfg.model_path or cfg.model
        if not model_path:
            raise ValueError("hf_qwen backend requires --model-path")
        dtype = torch.bfloat16 if cfg.dtype == "bfloat16" else torch.float16
        self.processor = AutoProcessor.from_pretrained(
            model_path, trust_remote_code=cfg.trust_remote_code
        )
        self.model = AutoModelForImageTextToText.from_pretrained(
            model_path,
            torch_dtype=dtype,
            device_map="auto",
            trust_remote_code=cfg.trust_remote_code,
        )

    def generate(self, sample: dict[str, Any], prompt: str) -> str:
        messages = qwen_messages(sample, prompt, self.cfg)
        image_inputs, video_inputs, video_kwargs = self.process_vision_info(
            messages, return_video_kwargs=True
        )
        if isinstance(video_kwargs.get("fps"), list):
            video_kwargs["fps"] = video_kwargs["fps"][0] if video_kwargs["fps"] else None
        text = self.processor.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True, add_vision_id=True
        )
        inputs = self.processor(
            text=[text],
            images=image_inputs,
            videos=video_inputs,
            padding=True,
            return_tensors="pt",
            **video_kwargs,
        ).to(self.model.device)
        with self.torch.no_grad():
            outputs = self.model.generate(
                **inputs,
                max_new_tokens=self.cfg.max_new_tokens,
                do_sample=self.cfg.temperature > 0,
                temperature=max(self.cfg.temperature, 1e-5),
            )
        trimmed = [out[len(inp) :] for inp, out in zip(inputs.input_ids, outputs)]
        return self.processor.batch_decode(
            trimmed, skip_special_tokens=True, clean_up_tokenization_spaces=False
        )[0]


class OpenAICompatibleGenerator:
    name = "openai_compatible"

    def __init__(self, cfg: GeneratorConfig):
        from openai import OpenAI

        api_key = cfg.api_key or (os.environ.get(cfg.api_key_env) if cfg.api_key_env else None)
        self.cfg = cfg
        self.client = OpenAI(api_key=api_key or "EMPTY", base_url=cfg.base_url)
        if not cfg.model:
            raise ValueError("openai_compatible backend requires --model")

    def generate(self, sample: dict[str, Any], prompt: str) -> str:
        response = self.client.chat.completions.create(
            model=self.cfg.model,
            messages=openai_messages(sample, prompt, self.cfg),
            temperature=self.cfg.temperature,
            max_tokens=self.cfg.max_new_tokens,
        )
        return response.choices[0].message.content or ""


class GeminiGenerator:
    name = "gemini"

    def __init__(self, cfg: GeneratorConfig):
        from google import genai
        from PIL import Image

        api_key = cfg.api_key or (os.environ.get(cfg.api_key_env) if cfg.api_key_env else None)
        if not api_key:
            raise ValueError("gemini backend requires --api-key or --api-key-env")
        self.cfg = cfg
        self.Image = Image
        self.client = genai.Client(api_key=api_key)
        self.model = cfg.model or "gemini-2.5-pro"

    def generate(self, sample: dict[str, Any], prompt: str) -> str:
        parts: list[Any] = [SYSTEM_PROMPT, prompt]
        for key, paths in select_camera_paths(
            sample, self.cfg.camera_keys, self.cfg.max_frames_per_camera
        ).items():
            parts.append(f"{key} frames, oldest to newest.")
            for path in paths:
                parts.append(self.Image.open(path))
        response = self.client.models.generate_content(model=self.model, contents=parts)
        return response.text or ""


def build_generator(cfg: GeneratorConfig) -> Generator:
    if cfg.backend == "dry_run":
        return DryRunGenerator()
    if cfg.backend == "hf_qwen":
        return HFQwenVLGenerator(cfg)
    if cfg.backend == "openai_compatible":
        return OpenAICompatibleGenerator(cfg)
    if cfg.backend == "gemini":
        return GeminiGenerator(cfg)
    raise ValueError(f"Unsupported generator backend: {cfg.backend}")
