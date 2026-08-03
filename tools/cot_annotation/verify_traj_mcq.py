#!/usr/bin/env python3
"""Phase 4: deterministic verifier + accuracy report + clean-data filter for blind MCQ CoT.

Compares the teacher's chosen token against the hidden oracle token (GT nearest codebook
prototype) with TWO verdict regimes:

  - strict: chosen_token_id == oracle_token_id (exact codebook match).
  - soft:   sim[oracle, chosen] >= --soft-threshold  (tolerates codebook quantization, i.e.
            a different-but-near-equivalent safe trajectory still counts).

A no-choice (teacher output unparseable) counts as wrong under both regimes (sim 0).

Outputs an accuracy report (strict/soft, position-bias check, difficulty breakdown) and,
optionally, a filtered clean dataset of teacher-correct samples whose teacher CoT is written
into ``cot_output`` so a downstream rewriter can build the SFT answer with the ORACLE token
as the supervised target.
"""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path
from typing import Any, Iterator

import numpy as np


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Verify blind MCQ choices vs oracle; report accuracy; emit clean data.")
    p.add_argument("--input", required=True, help="Annotated MCQ JSONL file, or a dir of annotated_mcq_*.jsonl shards.")
    p.add_argument("--output-dir", required=True)
    p.add_argument("--sim-matrix", required=True, help="traj_token_similarity_K{K}.npy (KxK in [0,1]).")
    p.add_argument("--soft-threshold", type=float, default=0.80, help="sim[oracle,chosen] >= this counts as soft-correct.")
    p.add_argument("--emit-filtered", action="store_true", help="Write the clean filtered dataset.")
    p.add_argument("--filter-mode", choices=["soft", "strict"], default="soft", help="Which verdict gates the filtered data.")
    p.add_argument("--filtered-output", default=None, help="Path for filtered JSONL (default <output-dir>/../08_filtered/filtered_mcq.jsonl).")
    return p.parse_args()


def _iter_inputs(input_path: Path) -> Iterator[dict[str, Any]]:
    if input_path.is_dir():
        files = sorted(input_path.glob("annotated_mcq_*.jsonl"))
        if not files:
            raise FileNotFoundError(f"No annotated_mcq_*.jsonl in {input_path}")
    else:
        files = [input_path]
    for f in files:
        with f.open("r", encoding="utf-8") as fh:
            for line in fh:
                if line.strip():
                    yield json.loads(line)


def _compose_cot_text(cot: dict[str, Any] | None, raw_text: str | None = None) -> str:
    if isinstance(cot, dict):
        parts = [
            ("Scene Description", cot.get("scene_description")),
            ("Critical Object Description", cot.get("critical_object_description")),
            ("Risk Assessment", cot.get("risk_assessment")),
            ("Route Reasoning", cot.get("route_reasoning")),
            ("Candidate Analysis", cot.get("candidate_analysis")),
            ("Decision", cot.get("chosen_reason")),
        ]
        blocks = [f"{label}:\n{str(value).strip()}" for label, value in parts if value and str(value).strip()]
        if blocks:
            return "\n\n".join(blocks).strip()
    # Free-form reasoning model: keep the raw reasoning, minus the trailing FINAL_CHOICE marker.
    if raw_text:
        text = re.sub(r"\n?FINAL[_\s]*CHOICE\W+[A-Za-z].*$", "", raw_text.strip(), flags=re.IGNORECASE | re.DOTALL)
        return text.strip()
    return ""


def _percentiles(arr: np.ndarray, ps=(50, 90, 95, 99)) -> dict[str, float]:
    if arr.size == 0:
        return {str(p): 0.0 for p in ps}
    return {str(p): float(np.percentile(arr, p)) for p in ps}


def main() -> None:
    args = parse_args()
    sim = np.load(args.sim_matrix)
    k = sim.shape[0]

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    if args.emit_filtered:
        if args.filtered_output:
            filtered_path = Path(args.filtered_output)
        else:
            filtered_path = out_dir.parent / "08_filtered" / "filtered_mcq.jsonl"
        filtered_path.parent.mkdir(parents=True, exist_ok=True)
        filtered_f = filtered_path.open("w", encoding="utf-8")
    else:
        filtered_path = None
        filtered_f = None

    total = with_choice = no_choice = 0
    strict_correct = soft_correct = 0
    sim_chosen_oracle: list[float] = []
    # position-bias: accuracy per oracle slot
    pos_total: dict[int, int] = {}
    pos_strict: dict[int, int] = {}
    # per-dataset breakdown (internal vs waymo, etc.)
    ds_stat: dict[str, dict[str, int]] = {}
    # difficulty: hardest distractor similarity per question (max sim of a non-oracle option)
    hardness: list[float] = []
    hardness_strict: list[int] = []
    n_filtered = 0

    try:
        for rec in _iter_inputs(Path(args.input)):
            mcq = rec.get("mcq") or {}
            ann = rec.get("mcq_annotation") or {}
            oracle = mcq.get("oracle_token_id")
            if oracle is None:
                continue
            oracle = int(oracle)
            total += 1
            ds = str(rec.get("dataset_name") or "unknown")
            d = ds_stat.setdefault(ds, {"n": 0, "no_choice": 0, "strict": 0, "soft": 0})
            d["n"] += 1
            pos = int(mcq.get("oracle_option_index", -1))
            pos_total[pos] = pos_total.get(pos, 0) + 1

            # hardest distractor similarity for this question
            opt_ids = [int(t) for t in mcq.get("option_token_ids", [])]
            distractor_sims = [float(sim[oracle, t]) for t in opt_ids if t != oracle]
            q_hardness = max(distractor_sims) if distractor_sims else 0.0
            hardness.append(q_hardness)

            chosen = ann.get("chosen_token_id")
            if chosen is None:
                no_choice += 1
                d["no_choice"] += 1
                sim_chosen_oracle.append(0.0)
                hardness_strict.append(0)
                continue
            with_choice += 1
            chosen = int(chosen)
            s = float(sim[oracle, chosen]) if 0 <= chosen < k else 0.0
            sim_chosen_oracle.append(s)
            is_strict = chosen == oracle
            is_soft = s >= args.soft_threshold
            strict_correct += int(is_strict)
            soft_correct += int(is_soft)
            d["strict"] += int(is_strict)
            d["soft"] += int(is_soft)
            pos_strict[pos] = pos_strict.get(pos, 0) + int(is_strict)
            hardness_strict.append(int(is_strict))

            keep = is_soft if args.filter_mode == "soft" else is_strict
            if filtered_f and keep:
                clean = dict(rec)
                clean["cot_output"] = _compose_cot_text(ann.get("cot"), ann.get("raw_text"))
                clean["mcq_verdict"] = {
                    "filter_mode": args.filter_mode,
                    "strict_correct": is_strict,
                    "soft_correct": is_soft,
                    "sim_chosen_oracle": round(s, 4),
                    "soft_threshold": args.soft_threshold,
                }
                # drop the bulky raw teacher text from the clean SFT record
                clean.pop("mcq_annotation", None)
                filtered_f.write(json.dumps(clean, ensure_ascii=False) + "\n")
                n_filtered += 1
    finally:
        if filtered_f:
            filtered_f.close()

    sim_arr = np.asarray(sim_chosen_oracle, dtype=np.float32)
    denom = max(total, 1)
    report = {
        "input": args.input,
        "sim_matrix": args.sim_matrix,
        "K": int(k),
        "soft_threshold": args.soft_threshold,
        "totals": {
            "questions": total,
            "with_choice": with_choice,
            "no_choice": no_choice,
            "no_choice_rate": round(no_choice / denom, 4),
        },
        "accuracy": {
            "strict": round(strict_correct / denom, 4),
            "soft": round(soft_correct / denom, 4),
            "strict_correct": strict_correct,
            "soft_correct": soft_correct,
            "note": "denominator includes no-choice (counted wrong). oracle = GT nearest codebook token.",
        },
        "sim_chosen_oracle": {
            "mean": float(sim_arr.mean()) if sim_arr.size else 0.0,
            "percentiles": _percentiles(sim_arr),
        },
        "position_bias": {
            str(p): {"n": pos_total[p], "strict_acc": round(pos_strict.get(p, 0) / max(pos_total[p], 1), 4)}
            for p in sorted(pos_total)
        },
        "by_dataset": {
            ds: {
                "n": v["n"],
                "strict_acc": round(v["strict"] / max(v["n"], 1), 4),
                "soft_acc": round(v["soft"] / max(v["n"], 1), 4),
                "no_choice": v["no_choice"],
            }
            for ds, v in sorted(ds_stat.items())
        },
        "difficulty": {
            "hardest_distractor_sim_mean": float(np.mean(hardness)) if hardness else 0.0,
            "hardest_distractor_sim_percentiles": _percentiles(np.asarray(hardness, dtype=np.float32)),
        },
        "filtered": {
            "enabled": bool(args.emit_filtered),
            "filter_mode": args.filter_mode,
            "kept": n_filtered,
            "kept_rate": round(n_filtered / denom, 4) if args.emit_filtered else None,
            "output": str(filtered_path) if filtered_path else None,
        },
    }
    (out_dir / "verify_report.json").write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False, indent=2), flush=True)


if __name__ == "__main__":
    main()
