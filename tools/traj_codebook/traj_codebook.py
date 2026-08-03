"""
Trajectory codebook builder.

This copy intentionally does not parse action tokens.  It builds a codebook
directly from structured future trajectories, either from prepared JSON files
with ``gt_trajectory`` or from Waymo E2E TFRecords with ``future_states``.
"""

from __future__ import annotations

import argparse
import json
import math
import re
from pathlib import Path
from typing import Any, Iterable

import numpy as np
from sklearn.cluster import MiniBatchKMeans


WAYMO_RAW_TRAJECTORY_HZ = 4.0
TARGET_TRAJECTORY_HZ = 2.0
NUM_WAYPOINTS = 10
XY_DIM = 2


def _as_xy10(value: Any, *, source: str) -> np.ndarray | None:
    traj = np.asarray(value, dtype=np.float32)
    if traj.ndim == 3 and traj.shape[0] == 1:
        traj = traj[0]
    if traj.ndim != 2 or traj.shape[0] < NUM_WAYPOINTS or traj.shape[1] < XY_DIM:
        return None
    traj = traj[:NUM_WAYPOINTS, :XY_DIM]
    if not np.isfinite(traj).all():
        return None
    return traj


def _parse_answer_trajectory(answer: str) -> np.ndarray | None:
    match = re.search(r"Future ego trajectory xy in meters:\s*\[(.*?)\]", answer)
    if not match:
        return None
    pairs = re.findall(r"\((-?\d+(?:\.\d+)?),\s*(-?\d+(?:\.\d+)?)\)", match.group(1))
    if len(pairs) < NUM_WAYPOINTS:
        return None
    return np.asarray([[float(x), float(y)] for x, y in pairs[:NUM_WAYPOINTS]], dtype=np.float32)


def iter_json_trajectories(paths: list[Path]) -> tuple[list[np.ndarray], dict[str, int]]:
    stats = {"files": 0, "rows": 0, "valid": 0, "skipped": 0}
    vectors: list[np.ndarray] = []

    def handle_record(record: dict[str, Any], source: str) -> None:
        stats["rows"] += 1
        traj = None
        if "gt_trajectory" in record:
            traj = _as_xy10(record["gt_trajectory"], source=source)
        if traj is None and isinstance(record.get("answer"), str):
            traj = _parse_answer_trajectory(record["answer"])
        if traj is None:
            stats["skipped"] += 1
            return
        vectors.append(traj.reshape(-1))
        stats["valid"] += 1

    for path in paths:
        if path.is_dir():
            files = sorted(path.glob("*.json")) + sorted(path.glob("*.jsonl"))
        else:
            files = [path]
        for file_path in files:
            stats["files"] += 1
            if file_path.suffix == ".jsonl":
                with file_path.open("r", encoding="utf-8") as f:
                    for line in f:
                        if line.strip():
                            handle_record(json.loads(line), str(file_path))
            elif file_path.suffix == ".json":
                with file_path.open("r", encoding="utf-8") as f:
                    handle_record(json.load(f), str(file_path))
            else:
                stats["skipped"] += 1

    return vectors, stats


def _waymo_future_xy10(frame: Any) -> np.ndarray | None:
    ratio = WAYMO_RAW_TRAJECTORY_HZ / TARGET_TRAJECTORY_HZ
    if not ratio.is_integer():
        raise ValueError(f"raw hz {WAYMO_RAW_TRAJECTORY_HZ} is not divisible by target hz {TARGET_TRAJECTORY_HZ}")
    step = int(ratio)
    start = step - 1

    xs = list(frame.future_states.pos_x)
    ys = list(frame.future_states.pos_y)
    indices = [start + i * step for i in range(NUM_WAYPOINTS)]
    if len(xs) <= indices[-1] or len(ys) <= indices[-1]:
        return None
    traj = np.asarray([[xs[i], ys[i]] for i in indices], dtype=np.float32)
    if not np.isfinite(traj).all():
        return None
    return traj


def iter_waymo_tfrecord_trajectories(
    data_roots: list[Path],
    glob_pattern: str,
    max_files: int | None,
    n_samples: int | None,
) -> tuple[list[np.ndarray], dict[str, int]]:
    try:
        import tensorflow as tf
        from waymo_open_dataset.protos import end_to_end_driving_data_pb2
    except Exception as exc:  # pragma: no cover - depends on optional Waymo env
        raise RuntimeError(
            "Waymo TFRecord input requires the Waymo environment. "
            "Run: source scripts/env/activate_waymo_py39.sh"
        ) from exc

    files: list[Path] = []
    for root in data_roots:
        if root.is_file():
            files.append(root)
        else:
            files.extend(sorted(root.glob(glob_pattern)))
    files = files[:max_files] if max_files is not None else files
    if not files:
        raise FileNotFoundError(f"No Waymo TFRecord files found for pattern {glob_pattern}")

    stats = {"files": len(files), "rows": 0, "valid": 0, "skipped": 0}
    vectors: list[np.ndarray] = []
    for file_path in files:
        dataset = tf.data.TFRecordDataset(str(file_path), compression_type="")
        for raw_tensor in dataset:
            stats["rows"] += 1
            frame = end_to_end_driving_data_pb2.E2EDFrame()
            try:
                frame.ParseFromString(raw_tensor.numpy())
                traj = _waymo_future_xy10(frame)
            except Exception:
                traj = None
            if traj is None:
                stats["skipped"] += 1
                continue
            vectors.append(traj.reshape(-1))
            stats["valid"] += 1
            if n_samples is not None and len(vectors) >= n_samples:
                return vectors, stats
    return vectors, stats


def iter_npy_trajectories(paths: list[Path]) -> tuple[list[np.ndarray], dict[str, int]]:
    """Load pre-extracted (N, 20) float32 trajectory-vector npy files.

    Each file is a stack of flattened 10-waypoint xy vectors produced by
    extract_waymo_traj_vectors.py / extract_internal_traj_vectors.py. Rows are
    validated to be finite (N, NUM_WAYPOINTS*XY_DIM) and concatenated in the
    given order (order is preserved for downstream index-based remapping).
    """
    stats = {"files": 0, "rows": 0, "valid": 0, "skipped": 0}
    vectors: list[np.ndarray] = []
    for path in paths:
        arr = np.load(str(path)).astype(np.float32)
        stats["files"] += 1
        if arr.ndim != 2 or arr.shape[1] != NUM_WAYPOINTS * XY_DIM:
            raise ValueError(
                f"{path}: expected (N, {NUM_WAYPOINTS * XY_DIM}) vectors, got {arr.shape}"
            )
        finite = np.isfinite(arr).all(axis=1)
        stats["rows"] += int(arr.shape[0])
        stats["skipped"] += int((~finite).sum())
        kept = arr[finite]
        stats["valid"] += int(kept.shape[0])
        vectors.extend(kept)
    return vectors, stats


def load_vectors(args: argparse.Namespace) -> tuple[np.ndarray, dict[str, Any]]:
    paths = [Path(p) for p in args.data]
    if args.input_format == "waymo_tfrecord":
        vectors, stats = iter_waymo_tfrecord_trajectories(paths, args.glob_pattern, args.max_files, args.n_samples)
    elif args.input_format == "json":
        vectors, stats = iter_json_trajectories(paths)
    elif args.input_format == "npy":
        vectors, stats = iter_npy_trajectories(paths)
    else:
        raise ValueError(f"Unsupported input format: {args.input_format}")

    if not vectors:
        raise RuntimeError("No valid trajectories were loaded.")

    vectors_np = np.stack(vectors).astype(np.float32)
    if args.n_samples is not None and len(vectors_np) > args.n_samples:
        rng = np.random.default_rng(args.seed)
        indices = rng.choice(len(vectors_np), size=args.n_samples, replace=False)
        vectors_np = vectors_np[indices]
    stats["used"] = int(len(vectors_np))
    return vectors_np, stats


def nearest_codebook_indices(vectors: np.ndarray, codebook: np.ndarray, batch_size: int = 10000) -> np.ndarray:
    codebook_sq = np.sum(codebook**2, axis=1)
    out = []
    for start in range(0, len(vectors), batch_size):
        batch = vectors[start : start + batch_size]
        dists = np.sum(batch**2, axis=1, keepdims=True) + codebook_sq[None, :] - 2 * batch @ codebook.T
        out.append(np.argmin(dists, axis=1))
    return np.concatenate(out)


def evaluate_codebook(vectors: np.ndarray, codebook: np.ndarray, assignments: np.ndarray) -> dict[str, Any]:
    reconstructed = codebook[assignments]
    orig_pts = vectors.reshape(-1, NUM_WAYPOINTS, XY_DIM)
    recon_pts = reconstructed.reshape(-1, NUM_WAYPOINTS, XY_DIM)
    per_point_error = np.linalg.norm(orig_pts - recon_pts, axis=2)
    ade_per_sample = per_point_error.mean(axis=1)
    fde_per_sample = per_point_error[:, -1]
    cluster_sizes = np.bincount(assignments, minlength=len(codebook))

    return {
        "num_samples": int(len(vectors)),
        "num_clusters": int(len(codebook)),
        "ade": float(ade_per_sample.mean()),
        "fde": float(fde_per_sample.mean()),
        "ade_percentiles": {str(p): float(np.percentile(ade_per_sample, p)) for p in [50, 90, 95, 99]},
        "fde_percentiles": {str(p): float(np.percentile(fde_per_sample, p)) for p in [50, 90, 95, 99]},
        "ade_max": float(ade_per_sample.max()),
        "fde_max": float(fde_per_sample.max()),
        "unique_tokens": int(np.count_nonzero(cluster_sizes)),
        "utilization": float(np.count_nonzero(cluster_sizes) / len(codebook)),
        "cluster_size_min": int(cluster_sizes.min()),
        "cluster_size_max": int(cluster_sizes.max()),
        "cluster_size_mean": float(cluster_sizes.mean()),
    }


def build_codebook(vectors: np.ndarray, n_clusters: int, seed: int) -> np.ndarray:
    if n_clusters > len(vectors):
        raise ValueError(f"n_clusters={n_clusters} cannot exceed num_samples={len(vectors)}")
    kmeans = MiniBatchKMeans(
        n_clusters=n_clusters,
        batch_size=min(10000, max(100, len(vectors))),
        max_iter=300,
        random_state=seed,
        n_init=10,
        verbose=0,
    )
    kmeans.fit(vectors)
    return kmeans.cluster_centers_.astype(np.float32)


def write_outputs(args: argparse.Namespace, vectors: np.ndarray, stats: dict[str, Any], codebook: np.ndarray) -> None:
    save_dir = Path(args.save_dir)
    save_dir.mkdir(parents=True, exist_ok=True)

    assignments = nearest_codebook_indices(vectors, codebook, args.assign_batch_size)
    metrics = evaluate_codebook(vectors, codebook, assignments)
    time_offsets_s = [round((i + 1) / TARGET_TRAJECTORY_HZ, 3) for i in range(NUM_WAYPOINTS)]

    vectors_path = save_dir / f"traj_vectors_{len(vectors)}.npy"
    codebook_path = save_dir / f"traj_codebook_K{len(codebook)}.npy"
    codebook_waypoints_path = save_dir / f"traj_codebook_K{len(codebook)}_waypoints.npy"
    assignments_path = save_dir / f"assignments_{len(vectors)}_K{len(codebook)}.npy"
    metrics_path = save_dir / f"traj_codebook_K{len(codebook)}_metrics.json"
    manifest_path = save_dir / "manifest.json"

    np.save(vectors_path, vectors)
    np.save(codebook_path, codebook)
    np.save(codebook_waypoints_path, codebook.reshape(-1, NUM_WAYPOINTS, XY_DIM))
    np.save(assignments_path, assignments)

    manifest = {
        "input_format": args.input_format,
        "data": args.data,
        "glob_pattern": args.glob_pattern,
        "max_files": args.max_files,
        "n_samples_requested": args.n_samples,
        "n_clusters": len(codebook),
        "seed": args.seed,
        "waypoint_interval_s": 1.0 / TARGET_TRAJECTORY_HZ,
        "num_waypoints": NUM_WAYPOINTS,
        "time_offsets_s": time_offsets_s,
        "vector_shape": list(vectors.shape),
        "loader_stats": stats,
        "outputs": {
            "vectors": str(vectors_path),
            "codebook": str(codebook_path),
            "codebook_waypoints": str(codebook_waypoints_path),
            "assignments": str(assignments_path),
            "metrics": str(metrics_path),
            "manifest": str(manifest_path),
        },
    }

    with metrics_path.open("w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2, ensure_ascii=False)
    with manifest_path.open("w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2, ensure_ascii=False)

    print(json.dumps({"metrics": metrics, "manifest": manifest}, indent=2, ensure_ascii=False))


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Build a 10-waypoint trajectory codebook from structured GT trajectories.")
    parser.add_argument(
        "--data",
        nargs="+",
        default=["${PUBLIC_DATA_ROOT}/waymo_e2e"],
        help="Input paths: Waymo TFRecord root/files for waymo_tfrecord, or JSON/JSONL files/directories for json.",
    )
    parser.add_argument("--input-format", choices=["waymo_tfrecord", "json", "npy"], default="waymo_tfrecord")
    parser.add_argument("--glob-pattern", default="training*.tfrecord-*")
    parser.add_argument("--max-files", type=int, default=1)
    parser.add_argument("--n-samples", type=int, default=256)
    parser.add_argument("--n-clusters", type=int, default=32)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--assign-batch-size", type=int, default=10000)
    parser.add_argument(
        "--save-dir",
        default="outputs/traj_codebook/waymo_smoke",
        help="Output directory inside the repo by default.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.n_samples is not None and args.n_samples <= 0:
        args.n_samples = None
    vectors, stats = load_vectors(args)
    codebook = build_codebook(vectors, args.n_clusters, args.seed)
    write_outputs(args, vectors, stats, codebook)


if __name__ == "__main__":
    main()
