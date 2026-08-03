#!/usr/bin/env python3
"""Rebuild MCQ500 val jsonl across (option-count, similarity-band) settings.

For the ablation study (option-count N x similarity difficulty sim_high), regenerate
the candidate options for each of the 500 questions while keeping the prompt body
(scene / trajectory / PART-1 plan instructions) byte-identical per question. Only the
option block (extra_info.options_prompt + reward_model.ground_truth oracle_letter /
option_letters) is regenerated.

Reuses build_traj_mcq._pick_hard_negatives + _record_rng + _load_waypoints (no reimpl).
CV / scale distractors are DISABLED (num_cv_distractors=0, num_scale_matched=0) so the
ablation attributes effects purely to the hard-negative similarity band.

Outputs one verl-val-format jsonl per (N, sim_high) cell + a sampling-rate log.
"""
from __future__ import annotations
import json
import sys
from pathlib import Path
import numpy as np

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))

from tools.cot_annotation.build_traj_mcq import (  # noqa: E402
    _pick_hard_negatives, _record_rng, _load_waypoints, OPTION_LETTERS,
)

# ---- inputs ----
VAL_ORIG = Path("${ARTIFACT_ROOT}/mcq500_test_20260714/causal_mcq_500_val.jsonl")
POOL = REPO / "outputs/causal_mcq_500_20260714/03_mcq/causal_mcq_500.jsonl"
SIM = REPO / "outputs/traj_token_mcq_test100_20260617_210105/03_codebook/traj_token_similarity_K8192.npy"
CODEBOOK_WP = REPO / "outputs/traj_token_mcq_test100_20260617_210105/03_codebook/traj_codebook_K8192_waypoints.npy"

# ---- output ----
OUT_DIR = Path("${ARTIFACT_ROOT}/mcq500_test_ablation")

SIM_LOW = 0.30
BASE_SEED = 20260722
DECIMALS = 2

NS = [2, 4, 6, 8, 10]
SIM_HIGHS = [0.50, 0.70, 0.85, 0.95]


def fmt_wp(wp: np.ndarray) -> str:
    """Format a 10x2 waypoint array as the options_prompt inner tuple list."""
    return ", ".join(f"({float(x):.2f},{float(y):.2f})" for x, y in wp)


def parse_options_prompt_template(sample_opt: str) -> tuple[str, str]:
    """Split an options_prompt string into (prefix, suffix) around the Option block.

    prefix  = everything up to and including 'Below are the candidate ... best choice.\\n'
    suffix  = everything after the last option's waypoints line (the 'Pick the candidate ...' footer)
    """
    import re
    # Find the start of 'Option A'
    m_start = re.search(r"\n(Option [A-Z]\n)", sample_opt)
    assert m_start is not None, "cannot locate 'Option A' in options_prompt"
    prefix = sample_opt[: m_start.start() + 1]  # include trailing \n before Option A
    # Find last option line end: last 'waypoints xy: [...]\n'
    m_last = list(re.finditer(r"Option [A-Z]\n  waypoints xy: \[[^\]]*\]\n", sample_opt))
    assert m_last, "no option lines matched"
    suffix = sample_opt[m_last[-1].end():]
    return prefix, suffix


def build_options_prompt(prefix: str, suffix: str, cand_waypoints: list[np.ndarray]) -> str:
    blocks = []
    for i, wp in enumerate(cand_waypoints):
        blocks.append(f"Option {OPTION_LETTERS[i]}\n  waypoints xy: [{fmt_wp(wp)}]\n")
    return prefix + "".join(blocks) + suffix


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    # Load 500 original val records + pool oracle token ids, paired per token by
    # appearance order (the pool has 2 duplicate tokens with different oracle ids,
    # so a token->record dict would clobber one row; pair by per-token appearance order).
    from collections import defaultdict, OrderedDict
    val_list_by_token: dict[str, list[dict]] = defaultdict(list)
    with open(VAL_ORIG) as f:
        for line in f:
            r = json.loads(line)
            val_list_by_token[r["extra_info"]["token"]].append(r)
    pool_list_by_token: dict[str, list[int]] = defaultdict(list)
    order: list[tuple[str, int]] = []
    with open(POOL) as f:
        for line in f:
            r = json.loads(line)
            tok = r["token"]
            pool_list_by_token[tok].append(int(r["mcq"]["oracle_token_id"]))
            order.append((tok, len(pool_list_by_token[tok]) - 1))

    # sanity: alignment (same multiset of (token, idx) pairs)
    for tok, lst in val_list_by_token.items():
        assert len(lst) == len(pool_list_by_token[tok]), f"per-token count mismatch at {tok}"
    total_pairs = sum(len(v) for v in val_list_by_token.values())
    assert total_pairs == 500, f"total pairs {total_pairs} != 500"
    print(f"# aligned questions: {total_pairs} ({len(val_list_by_token)} unique tokens, {sum(1 for v in val_list_by_token.values() if len(v)>1)} duplicated)")

    sim = np.load(SIM)  # (K,K)
    waypoints = _load_waypoints(CODEBOOK_WP)  # (K,10,2)
    print(f"sim={sim.shape} wp={waypoints.shape}")

    # Extract options_prompt prefix/suffix from the first val record (template is uniform).
    first_tok, first_idx = order[0]
    sample_opt = val_list_by_token[first_tok][first_idx]["extra_info"]["options_prompt"]
    prefix, suffix = parse_options_prompt_template(sample_opt)
    # verify template uniformity across 10 random records
    import random
    rng_chk = random.Random(1)
    all_toks = list(val_list_by_token.keys())
    for t in rng_chk.sample(all_toks, 10):
        rec0 = val_list_by_token[t][0]
        p, s = parse_options_prompt_template(rec0["extra_info"]["options_prompt"])
        assert p == prefix and s == suffix, f"options_prompt template not uniform at {t}"
    print("options_prompt prefix/suffix template uniform across sampled records ✓")
    print(f"  prefix[:80]={prefix[:80]!r}")
    print(f"  suffix[:80]={suffix[:80]!r}")

    log_lines = ["setting,n_q,band_full(relaxed=0),relaxed_fill,strategy_band,strategy_relaxed,mean_band_avail,min_band_avail"]
    for N in NS:
        need = N - 1
        for sh in SIM_HIGHS:
            tag = f"N{N:02d}_sim{int(sh * 100):03d}"
            out_path = OUT_DIR / f"causal_mcq_500_val_{tag}.jsonl"
            strat_counts: dict[str, int] = {"band": 0, "relaxed": 0}
            band_avails: list[int] = []
            n_written = 0
            with open(out_path, "w") as dst:
                for tok, idx in order:
                    oracle = pool_list_by_token[tok][idx]
                    rec = json.loads(json.dumps(val_list_by_token[tok][idx]))  # deep copy
                    sim_row = sim[oracle]
                    rng = _record_rng(BASE_SEED, f"{tok}:{idx}:{tag}")
                    distractors, strategy = _pick_hard_negatives(
                        oracle, sim_row, need, SIM_LOW, sh, rng,
                        scale=None, num_scale_matched=0,
                    )
                    # classify
                    strat_key = "band" if strategy.endswith("band") else "relaxed"
                    strat_counts[strat_key] += 1
                    band_avails.append(int(((sim_row >= SIM_LOW) & (sim_row <= sh) & (np.arange(sim_row.shape[0]) != oracle)).sum()))

                    option_ids = [oracle] + list(distractors)
                    perm = rng.permutation(len(option_ids))
                    shuffled_ids = [option_ids[i] for i in perm]
                    oracle_pos = shuffled_ids.index(oracle)
                    cand_wps = [waypoints[tid] for tid in shuffled_ids]
                    rec["extra_info"]["options_prompt"] = build_options_prompt(prefix, suffix, cand_wps)
                    rec["extra_info"]["oracle_letter"] = OPTION_LETTERS[oracle_pos]
                    rec["extra_info"]["option_letters"] = OPTION_LETTERS[:N]
                    rec["reward_model"]["ground_truth"]["oracle_letter"] = OPTION_LETTERS[oracle_pos]
                    rec["reward_model"]["ground_truth"]["option_letters"] = OPTION_LETTERS[:N]
                    dst.write(json.dumps(rec, ensure_ascii=False) + "\n")
                    n_written += 1
            ba = np.array(band_avails)
            log_lines.append(
                f"{tag},{n_written},{strat_counts['band']},{strat_counts['relaxed']},"
                f"{strat_counts['band']},{strat_counts['relaxed']},{ba.mean():.1f},{ba.min()}"
            )
            print(f"  {tag}: wrote {n_written} | band_full={strat_counts['band']} relaxed={strat_counts['relaxed']} | band_avail mean={ba.mean():.0f} min={ba.min()}")

    log_path = OUT_DIR / "ablation_sampling_log.csv"
    with open(log_path, "w") as f:
        f.write("\n".join(log_lines) + "\n")
    print(f"\nsampling log -> {log_path}")


if __name__ == "__main__":
    main()
