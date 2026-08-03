#!/usr/bin/env python3
"""Build a normalized token-to-token similarity matrix for trajectory tokens."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np


def _load_waypoints(path: Path) -> np.ndarray:
    arr = np.load(path)
    if arr.ndim == 2 and arr.shape[1] >= 20:
        arr = arr[:, :20].reshape(arr.shape[0], 10, 2)
    elif arr.ndim == 3 and arr.shape[1] >= 10 and arr.shape[2] >= 2:
        arr = arr[:, :10, :2]
    else:
        raise ValueError(f"Unsupported codebook shape {arr.shape}; expected Kx20 or Kx10x2.")
    if not np.isfinite(arr).all():
        raise ValueError(f"Codebook contains non-finite values: {path}")
    return arr.astype(np.float32)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--codebook", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--metadata-output", default=None, type=Path)
    args = parser.parse_args()

    waypoints = _load_waypoints(args.codebook)
    delta = waypoints[:, None, :, :] - waypoints[None, :, :, :]
    ade = np.linalg.norm(delta, axis=-1).mean(axis=-1).astype(np.float32)
    d_min = float(ade.min())
    d_max = float(ade.max())
    if d_max <= d_min:
        sim = np.ones_like(ade, dtype=np.float32)
    else:
        sim = 1.0 - (ade - d_min) / (d_max - d_min)
        sim = np.clip(sim, 0.0, 1.0).astype(np.float32)
    np.fill_diagonal(sim, 1.0)

    args.output.parent.mkdir(parents=True, exist_ok=True)
    np.save(args.output, sim)
    metadata = {
        "schema_version": 1,
        "codebook": str(args.codebook),
        "output": str(args.output),
        "num_tokens": int(sim.shape[0]),
        "distance": "pairwise_ADE_over_10_xy_waypoints",
        "normalization": "score = 1 - (ade - global_min) / (global_max - global_min), clipped to [0,1]; diagonal forced to 1",
        "ade_min": d_min,
        "ade_max": d_max,
        "ade_mean": float(ade.mean()),
        "ade_percentiles": {str(p): float(np.percentile(ade, p)) for p in [1, 5, 50, 95, 99]},
    }
    metadata_path = args.metadata_output or args.output.with_suffix(".json")
    metadata_path.parent.mkdir(parents=True, exist_ok=True)
    metadata_path.write_text(json.dumps(metadata, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(metadata, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
