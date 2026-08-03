#!/usr/bin/env python3
"""Phase 2: build a multiple-choice question (MCQ) per driving sample for blind teacher CoT.

For every record that already carries an oracle ``traj_token_id`` (the GT
trajectory's nearest codebook token, assigned upstream), this
tool constructs a single-answer MCQ:

  - 1 positive  = the oracle token (GT nearest codebook prototype)
  - N-1 distractors = HARD NEGATIVES sampled from the token-to-token similarity matrix
    inside a "goldilocks" band [sim_low, sim_high]: plausible enough not to be trivially
    rejected, distinct enough that picking them is genuinely wrong.

Options are shuffled (deterministic per record) so the oracle is not always in the same
slot; the oracle slot is recorded for the verifier. Each option is expanded to its 5s
waypoint sequence plus a derived semantic action label so the teacher can reason over it
without ever seeing the GT trajectory or which option is the oracle.

Reuses the codebook artifacts and ``action_instruction`` from the existing pipeline; does
NOT touch any existing file. Scales to large K (similarity matrix is the only KxK object;
each sample only indexes one row).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path
from typing import Any

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[2]
# Force repo root to the FRONT so our `tools` package wins over any same-named
# package on PYTHONPATH (e.g. a conda env's bundled `tools`).
sys.path = [p for p in sys.path if p != str(REPO_ROOT)]
sys.path.insert(0, str(REPO_ROOT))

# Reuse the waypoint->semantic-action derivation from the existing annotator (no re-impl).
from tools.cot_annotation.annotate_vllm_unified import action_instruction  # noqa: E402

OPTION_LETTERS = [chr(ord("A") + i) for i in range(26)]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Build per-sample traj-token MCQs with hard negatives.")
    parser.add_argument("--input", required=True, help="Oracle-annotated unified JSONL (has traj_token_id).")
    parser.add_argument("--output", required=True, help="Output MCQ JSONL.")
    parser.add_argument("--codebook-waypoints", required=True, help="traj_codebook_K{K}_waypoints.npy (Kx10x2).")
    parser.add_argument("--sim-matrix", required=True, help="traj_token_similarity_K{K}.npy (KxK in [0,1]).")
    parser.add_argument("--num-candidates", type=int, default=6, help="Total options per question (1 oracle + N-1 distractors).")
    parser.add_argument("--sim-low", type=float, default=0.30, help="Lower bound of the hard-negative similarity band.")
    parser.add_argument("--sim-high", type=float, default=0.85, help="Upper bound of the hard-negative similarity band (avoid near-duplicates of the oracle).")
    parser.add_argument("--num-scale-matched", type=int, default=0,
                        help="Reserve this many distractors whose 5s endpoint displacement matches the "
                             "oracle's (within --scale-tol), defeating the match-current-speed shortcut. 0 = legacy.")
    parser.add_argument("--num-cv-distractors", type=int, default=0,
                        help="Force this many CONSTANT-VELOCITY distractors: the codebook token nearest to "
                             "the ego's straight-line const-velocity extrapolation (velocity*t). A speed-blind "
                             "picker that just extends current motion lands on this token; since the curated "
                             "samples have GT deviating from CV, it is a WRONG option. Records its slot for the "
                             "CV-token mis-pick metric. 0 = off (legacy).")
    parser.add_argument("--scale-tol", type=float, default=0.15,
                        help="Relative tolerance for scale-matched distractors (|s_cand - s_oracle| <= tol*s_oracle).")
    parser.add_argument("--scale-sim-high", type=float, default=None,
                        help="Upper sim bound for scale-matched distractors only (default = --sim-high). Looser value "
                             "(e.g. 0.92) captures same-scale tokens that sit just above the band; strict scoring "
                             "still counts them wrong, so the speed shortcut is still defeated.")
    parser.add_argument("--token-template", default="<traj_{id:06d}>")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--waypoint-decimals", type=int, default=2)
    parser.add_argument("--skipped-output", default=None, help="Optional JSONL for records with no oracle token.")
    return parser.parse_args()


def _load_waypoints(path: Path) -> np.ndarray:
    arr = np.load(path)
    if arr.ndim == 2 and arr.shape[1] >= 20:
        arr = arr[:, :20].reshape(arr.shape[0], 10, 2)
    elif arr.ndim == 3 and arr.shape[1] >= 10 and arr.shape[2] >= 2:
        arr = arr[:, :10, :2]
    else:
        raise ValueError(f"Unsupported codebook waypoint shape {arr.shape}; expected Kx20 or Kx10x2.")
    return arr.astype(np.float32)


def _record_rng(base_seed: int, record_key: str) -> np.random.Generator:
    """Deterministic per-record RNG so a rerun yields identical MCQs (resumable/idempotent)."""
    digest = hashlib.sha1(f"{base_seed}:{record_key}".encode("utf-8")).hexdigest()
    return np.random.default_rng(int(digest[:16], 16))


def _pick_hard_negatives(
    oracle: int,
    sim_row: np.ndarray,
    num_needed: int,
    sim_low: float,
    sim_high: float,
    rng: np.random.Generator,
    scale: np.ndarray | None = None,
    num_scale_matched: int = 0,
    scale_tol: float = 0.15,
    scale_sim_high: float | None = None,
    exclude: set[int] | None = None,
) -> tuple[list[int], str]:
    """Pick num_needed distractor token ids. Prefer the [sim_low, sim_high] band; degrade gracefully.

    When ``num_scale_matched`` > 0 and a per-token ``scale`` vector (e.g. 5s endpoint
    displacement) is given, FIRST reserve that many distractors whose displacement scale is
    within ``scale_tol`` (relative) of the oracle's scale but whose shape/direction still
    differs (sim < sim_high). This defeats the "match-current-speed / pick-the-token-whose-
    displacement-is-closest-to-ego-velocity" shortcut: the oracle is no longer the unique
    candidate at its speed scale, so a purely kinematic rule can no longer single it out.
    The rest of the slots are filled with the usual similarity-band hard negatives.

    Returns (distractor_ids, strategy_tag).
    """
    k = sim_row.shape[0]
    all_ids = np.arange(k)
    mask_self = all_ids != oracle
    if exclude:
        # Forced distractors (e.g. the CV token) are already counted in `chosen`; never let the
        # band/scale picker re-select them (would duplicate an option).
        excl = np.zeros(k, dtype=bool)
        for e in exclude:
            if 0 <= int(e) < k:
                excl[int(e)] = True
        mask_self = mask_self & ~excl
    chosen: list[int] = []
    used_scale = False

    # 1) speed-scale-matched distractors (anti-shortcut): same displacement scale, different shape.
    if num_scale_matched > 0 and scale is not None:
        s0 = float(scale[oracle])
        # Same-scale tokens tend to sit just above sim_high (similar magnitude => similar shape),
        # so the scale quota uses its own, looser upper bound; strict scoring (exact token) still
        # counts picking them as wrong, which is what defeats the speed shortcut.
        ssh = sim_high if scale_sim_high is None else scale_sim_high
        if s0 > 1e-6:
            scale_ok = (
                mask_self
                & (np.abs(scale - s0) <= scale_tol * s0)
                & (sim_row < ssh)
            )
            sm_ids = all_ids[scale_ok]
            if len(sm_ids):
                # Nearest-scale first: hug the oracle's displacement so a "pick the candidate whose
                # displacement is closest to ego speed" rule cannot single the oracle out.
                sm_ids = sm_ids[np.argsort(np.abs(scale[sm_ids] - s0), kind="stable")]
                take = int(min(num_scale_matched, num_needed, len(sm_ids)))
                chosen.extend(int(i) for i in sm_ids[:take])
                used_scale = take > 0

    already = set(chosen)
    remaining_needed = num_needed - len(chosen)

    def _fill_band(strict_band: bool) -> str:
        nonlocal chosen
        in_band = mask_self & (sim_row >= sim_low) & (sim_row <= sim_high)
        band_ids = [int(i) for i in all_ids[in_band] if int(i) not in already and int(i) not in set(chosen)]
        rng.shuffle(band_ids)
        need = num_needed - len(chosen)
        if len(band_ids) >= need:
            chosen.extend(band_ids[:need])
            return "band"
        # Not enough in-band: take all, then fill with most-similar remaining below sim_high.
        chosen.extend(band_ids)
        taken = set(chosen) | already
        remaining_mask = mask_self & (sim_row < sim_high)
        remaining_ids = [int(i) for i in all_ids[remaining_mask] if int(i) not in taken]
        remaining_ids = sorted(remaining_ids, key=lambda t: -sim_row[t])  # most similar first
        for tid in remaining_ids:
            if len(chosen) >= num_needed:
                break
            chosen.append(tid)
        # Last resort (tiny codebooks): anything except oracle/used to guarantee N options.
        if len(chosen) < num_needed:
            taken = set(chosen) | already
            pool = [int(i) for i in all_ids[mask_self] if int(i) not in taken]
            rng.shuffle(pool)
            chosen.extend(pool[: num_needed - len(chosen)])
        return "relaxed"

    band_tag = _fill_band(True) if remaining_needed > 0 else "band"

    if used_scale:
        strategy = "scale_matched+" + band_tag
    else:
        strategy = "hard_negative_band" if band_tag == "band" else "hard_negative_relaxed"
    return sorted(chosen[:num_needed]), strategy


def _candidate_payload(
    token_id: int,
    waypoints: np.ndarray,
    sim_to_oracle: float,
    token_template: str,
    decimals: int,
) -> dict[str, Any]:
    wp = waypoints[token_id]
    return {
        "token_id": int(token_id),
        "special_token": token_template.format(id=int(token_id)),
        "action_label": action_instruction(wp),
        "waypoints_xy": [[round(float(x), decimals), round(float(y), decimals)] for x, y in wp],
        "sim_to_oracle": round(float(sim_to_oracle), 4),
    }


def _cv_trajectory(record: dict[str, Any], num_pts: int = 10, dt: float = 0.5) -> np.ndarray | None:
    """Constant-velocity straight-line extrapolation of the ego state -> (num_pts, 2).

    cv[i] = velocity * dt * (i+1), i=0..num_pts-1 (t = 0.5s .. 5.0s). This is exactly what a
    speed-blind picker that just extends the current motion would predict. Returns None when
    there is no usable velocity (no motion to extend)."""
    v = record.get("velocity")
    if not v or len(v) < 2:
        return None
    vel = np.asarray(v[:2], dtype=np.float32)
    if float(np.linalg.norm(vel)) < 1e-3:
        return None
    return np.stack([vel * dt * (i + 1) for i in range(num_pts)]).astype(np.float32)


def _nearest_token(traj: np.ndarray, codebook_waypoints: np.ndarray) -> int:
    """Codebook token nearest to ``traj`` (10x2) under the SAME metric the oracle uses.

    The oracle is assigned upstream as the nearest k-means centroid = argmin of
    squared L2 over the flattened 20-dim waypoint vector. We
    mirror that exactly so the CV token is genuinely the option a const-velocity picker lands
    on under the same codebook."""
    flat_cb = codebook_waypoints.reshape(codebook_waypoints.shape[0], -1)  # (K, 20)
    flat_t = traj.reshape(-1)  # (20,)
    d = ((flat_cb - flat_t[None, :]) ** 2).sum(axis=1)  # (K,)
    return int(np.argmin(d))


def main() -> None:
    args = parse_args()
    if args.num_candidates < 2:
        raise ValueError("--num-candidates must be >= 2")

    waypoints = _load_waypoints(Path(args.codebook_waypoints))
    sim = np.load(args.sim_matrix)
    k = waypoints.shape[0]
    if sim.shape != (k, k):
        raise ValueError(f"sim matrix shape {sim.shape} does not match codebook K={k}")
    # Per-token displacement scale (5s endpoint distance) for the anti-shortcut scale quota.
    endpoint_scale = np.linalg.norm(waypoints[:, -1, :], axis=1).astype(np.float32)  # (K,)
    time_offsets_s = [round((i + 1) / 2.0, 3) for i in range(waypoints.shape[1])]

    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    skipped_path = Path(args.skipped_output) if args.skipped_output else None
    if skipped_path:
        skipped_path.parent.mkdir(parents=True, exist_ok=True)

    n_in = n_out = n_skipped = 0
    band_counts = {"hard_negative_band": 0, "hard_negative_relaxed": 0}
    oracle_pos_hist: dict[int, int] = {}
    cv_stats = {"forced": 0, "equals_oracle": 0, "no_velocity": 0}

    with open(args.input, "r", encoding="utf-8") as src, out_path.open("w", encoding="utf-8") as dst:
        skipped_f = skipped_path.open("w", encoding="utf-8") if skipped_path else None
        try:
            for line_idx, line in enumerate(src):
                if not line.strip():
                    continue
                n_in += 1
                record = json.loads(line)
                oracle = record.get("traj_token_id")
                if oracle is None or not (0 <= int(oracle) < k):
                    n_skipped += 1
                    if skipped_f:
                        skipped_f.write(line if line.endswith("\n") else line + "\n")
                    continue
                oracle = int(oracle)
                record_key = str(record.get("token") or record.get("id") or line_idx)
                rng = _record_rng(args.seed, record_key)

                # Forced CV distractor (anti-speed-shortcut): the token a const-velocity picker lands on.
                forced: list[int] = []
                cv_tid: int | None = None
                cv_equals_oracle = False
                if args.num_cv_distractors > 0:
                    cv_traj = _cv_trajectory(record)
                    if cv_traj is None:
                        cv_stats["no_velocity"] += 1
                    else:
                        cv_tid = _nearest_token(cv_traj, waypoints)
                        if cv_tid == oracle:
                            # GT≈CV at token resolution: this sample does NOT force causality; flag it.
                            cv_equals_oracle = True
                            cv_stats["equals_oracle"] += 1
                            cv_tid = None
                        else:
                            forced.append(cv_tid)
                            cv_stats["forced"] += 1

                distractors_extra, strategy = _pick_hard_negatives(
                    oracle, sim[oracle], args.num_candidates - 1 - len(forced),
                    args.sim_low, args.sim_high, rng,
                    scale=endpoint_scale, num_scale_matched=args.num_scale_matched,
                    scale_tol=args.scale_tol, scale_sim_high=args.scale_sim_high,
                    exclude=set(forced),
                )
                distractors = forced + [d for d in distractors_extra if d not in set(forced)]
                distractors = distractors[: args.num_candidates - 1]
                band_counts[strategy] = band_counts.get(strategy, 0) + 1

                option_ids = [oracle] + distractors
                perm = rng.permutation(len(option_ids))
                shuffled_ids = [option_ids[i] for i in perm]
                oracle_pos = shuffled_ids.index(oracle)
                oracle_pos_hist[oracle_pos] = oracle_pos_hist.get(oracle_pos, 0) + 1
                cv_pos = shuffled_ids.index(cv_tid) if (cv_tid is not None and cv_tid in shuffled_ids) else None

                candidates = []
                for slot, tid in enumerate(shuffled_ids):
                    payload = _candidate_payload(
                        tid, waypoints, sim[oracle, tid], args.token_template, args.waypoint_decimals
                    )
                    payload["letter"] = OPTION_LETTERS[slot]
                    candidates.append(payload)

                record["mcq"] = {
                    "num_candidates": args.num_candidates,
                    "option_token_ids": shuffled_ids,
                    "option_letters": OPTION_LETTERS[: len(shuffled_ids)],
                    "oracle_token_id": oracle,
                    "oracle_option_index": int(oracle_pos),
                    "oracle_option_letter": OPTION_LETTERS[oracle_pos],
                    "cv_token_id": cv_tid,
                    "cv_option_index": cv_pos,
                    "cv_option_letter": (OPTION_LETTERS[cv_pos] if cv_pos is not None else None),
                    "cv_equals_oracle": cv_equals_oracle,
                    "selection_strategy": strategy,
                    "sim_band": [args.sim_low, args.sim_high],
                    "time_offsets_s": time_offsets_s,
                    "candidates": candidates,
                }
                dst.write(json.dumps(record, ensure_ascii=False) + "\n")
                n_out += 1
        finally:
            if skipped_f:
                skipped_f.close()

    summary = {
        "input": args.input,
        "output": str(out_path),
        "codebook_waypoints": args.codebook_waypoints,
        "sim_matrix": args.sim_matrix,
        "K": int(k),
        "num_candidates": args.num_candidates,
        "sim_band": [args.sim_low, args.sim_high],
        "num_scale_matched": args.num_scale_matched,
        "scale_tol": args.scale_tol,
        "scale_sim_high": args.scale_sim_high,
        "num_cv_distractors": args.num_cv_distractors,
        "cv_stats": cv_stats,
        "records_in": n_in,
        "mcq_out": n_out,
        "skipped_no_oracle": n_skipped,
        "strategy_counts": band_counts,
        "oracle_position_hist": {str(p): c for p, c in sorted(oracle_pos_hist.items())},
    }
    (out_path.parent / "build_traj_mcq_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps(summary, ensure_ascii=False, indent=2), flush=True)


if __name__ == "__main__":
    main()
