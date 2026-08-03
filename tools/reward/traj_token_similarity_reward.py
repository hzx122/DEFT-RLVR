"""Rule reward based on predicted vs. ground-truth trajectory special tokens."""

from __future__ import annotations

import json
import os
import re
from pathlib import Path
from typing import Any

import numpy as np


TOKEN_RE = re.compile(r"<traj_(\d{6})>")
_SIMILARITY: np.ndarray | None = None
_TOKEN_COUNT: int | None = None


def _load_similarity() -> np.ndarray:
    global _SIMILARITY, _TOKEN_COUNT
    if _SIMILARITY is not None:
        return _SIMILARITY
    path = os.environ.get("TRAJ_TOKEN_SIMILARITY")
    if not path:
        raise RuntimeError("TRAJ_TOKEN_SIMILARITY must point to a .npy similarity matrix")
    sim = np.load(path)
    if sim.ndim != 2 or sim.shape[0] != sim.shape[1]:
        raise ValueError(f"Invalid similarity matrix shape {sim.shape}: {path}")
    _SIMILARITY = sim.astype(np.float32)
    _TOKEN_COUNT = int(sim.shape[0])
    return _SIMILARITY


def _pred_token_id(text: str) -> int | None:
    match = TOKEN_RE.search(text or "")
    if not match:
        return None
    return int(match.group(1))


def _gt_token_id(gt: dict[str, Any]) -> int | None:
    value = gt.get("traj_token_id")
    if value is not None:
        try:
            return int(value)
        except Exception:
            pass
    token = str(gt.get("traj_special_token") or "")
    match = TOKEN_RE.search(token)
    if match:
        return int(match.group(1))
    answer = str(gt.get("answer") or "")
    match = TOKEN_RE.search(answer)
    if match:
        return int(match.group(1))
    return None


def _token_map_info() -> dict[str, Any]:
    path = os.environ.get("TRAJ_TOKEN_MAP")
    if not path:
        return {}
    try:
        with Path(path).open("r", encoding="utf-8") as f:
            data = json.load(f)
        return {"token_map": path, "num_traj_tokens": data.get("num_traj_tokens")}
    except Exception as exc:
        return {"token_map": path, "token_map_error": repr(exc)}


def compute_score(
    data_source: str | None = None,
    solution_str: str = "",
    ground_truth: Any = None,
    extra_info: dict[str, Any] | None = None,
    **_: Any,
) -> dict[str, Any]:
    sim = _load_similarity()
    gt = ground_truth if isinstance(ground_truth, dict) else {}
    pred_id = _pred_token_id(str(solution_str or ""))
    gt_id = _gt_token_id(gt)
    valid = (
        pred_id is not None
        and gt_id is not None
        and 0 <= pred_id < sim.shape[0]
        and 0 <= gt_id < sim.shape[0]
    )
    score = float(sim[pred_id, gt_id]) if valid else 0.0
    return {
        "score": score,
        "pred_traj_token_id": -1 if pred_id is None else int(pred_id),
        "gt_traj_token_id": -1 if gt_id is None else int(gt_id),
        "has_valid_pred_traj_token": int(valid),
        "data_source": str(data_source or ""),
        "task_type": str(gt.get("task_type") or (extra_info or {}).get("task_type") or ""),
        **_token_map_info(),
    }
