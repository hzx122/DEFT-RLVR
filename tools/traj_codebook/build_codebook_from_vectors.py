#!/usr/bin/env python3
"""Rebuild a traj codebook directly from precomputed pool vector .npy files (no re-decoding).

Reuses ``build_codebook`` from traj_codebook.py. Saves codebook (K×20), waypoints (K×10×2)
and manifest in the same naming convention so downstream tools work unchanged.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path = [p for p in sys.path if p != str(REPO_ROOT)]
sys.path.insert(0, str(REPO_ROOT))
from tools.traj_codebook.traj_codebook import build_codebook, NUM_WAYPOINTS, XY_DIM  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--vectors", nargs="+", required=True, help="One or more (N,20) .npy vector files; concatenated.")
    ap.add_argument("--n-clusters", type=int, required=True)
    ap.add_argument("--save-dir", required=True)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    parts = [np.load(p).astype(np.float32) for p in args.vectors]
    vectors = np.concatenate(parts, axis=0)
    if vectors.ndim != 2 or vectors.shape[1] < NUM_WAYPOINTS * XY_DIM:
        raise ValueError(f"vectors shape {vectors.shape} not (N,>=20)")
    vectors = vectors[:, : NUM_WAYPOINTS * XY_DIM]

    codebook = build_codebook(vectors, args.n_clusters, args.seed)
    save_dir = Path(args.save_dir)
    save_dir.mkdir(parents=True, exist_ok=True)
    K = len(codebook)
    cb_path = save_dir / f"traj_codebook_K{K}.npy"
    wp_path = save_dir / f"traj_codebook_K{K}_waypoints.npy"
    np.save(cb_path, codebook)
    np.save(wp_path, codebook.reshape(-1, NUM_WAYPOINTS, XY_DIM))
    manifest = {
        "vectors": args.vectors,
        "num_vectors": int(len(vectors)),
        "n_clusters": K,
        "seed": args.seed,
        "outputs": {"codebook": str(cb_path), "codebook_waypoints": str(wp_path)},
    }
    (save_dir / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(manifest, ensure_ascii=False, indent=2), flush=True)


if __name__ == "__main__":
    main()
