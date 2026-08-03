#!/usr/bin/env python3
"""case dump: 同一 CoT 同一 criterion K 次打分 PRESENT/NOT_PRESENT 翻转的具体例子。

读 V0 out-json 拿 group token + criteria + 翻转 (gi,ci) 清单, reload rollout 拿 CoT,
对指定 group 重打分 K 次捕获 present map, 打印每个翻转 criterion 的 K 次投票 + CoT 片段。
复用 _load_rl_index/_load_groups/_score_once。
"""
from __future__ import annotations
import argparse, json, re, sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from tools.reward.eval_rubric_signal_vs_noise_from_rollout import (  # noqa: E402
    _load_rl_index, _load_groups, _score_once,
)
from tools.reward.causal_mcq_reward import _extract_turn1_cot, _normalize_cot  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--v0-json", required=True)
    ap.add_argument("--rollout-dir", required=True)
    ap.add_argument("--rl-files", nargs="+", required=True)
    ap.add_argument("--judge-urls", required=True)
    ap.add_argument("--judge-model", default="default")
    ap.add_argument("--group-ids", nargs="+", type=int, required=True, help="1-based group ids to re-score")
    ap.add_argument("--k", type=int, default=5)
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--timeout", type=float, default=120.0)
    ap.add_argument("--retry", type=float, default=2.0)
    ap.add_argument("--max-attempts", type=int, default=5)
    ap.add_argument("--flip-thresh", type=float, default=0.3, help="只打印该 group 内 flip_rate>=此值的 criterion")
    args = ap.parse_args()

    from concurrent.futures import ThreadPoolExecutor, as_completed
    from tools.reward.judge_client import parse_judge_urls
    urls = parse_judge_urls(args.judge_urls)

    d = json.load(open(args.v0_json))
    groups_json = d["groups"]
    # reload rollout 拿真实 CoT(用同样的 step/n-groups/min-correct/max-rollouts 保证同 group)
    cfg = d["config"]
    rl_index = _load_rl_index(args.rl_files)
    from pathlib import Path as P
    rdir = P(args.rollout_dir)
    files = sorted(rdir.glob("*.jsonl"), key=lambda p: int(p.stem) if p.stem.isdigit() else 0)
    if cfg.get("steps"):
        files = [f for f in files if int(f.stem) in cfg["steps"]]
    groups = _load_groups([str(f) for f in files], rl_index,
                          cfg["n_groups"], cfg["min_correct"], cfg["max_rollouts"], cfg.get("steps"))
    # 从 V0 criteria 缓存加载并按 token 附上(复刻 eval 脚本阶段1 的结果)
    cache_path = cfg.get("criteria_cache")
    if cache_path and Path(cache_path).exists():
        cache = json.loads(Path(cache_path).read_text(encoding="utf-8"))
        for g in groups:
            g["criteria"] = cache.get(g["token"], [])
    else:
        print(f"[warn] 无 criteria 缓存 {cache_path}, 退出")
        return
    # token -> groups index
    tok2gi = {g["token"]: i for i, g in enumerate(groups)}

    for gid in args.group_ids:
        gj = groups_json[gid - 1]
        gi_real = tok2gi.get(gj["token"])
        if gi_real is None:
            print(f"[skip] group {gid} token {gj['token'][:16]} not in reloaded groups")
            continue
        g = groups[gi_real]
        crit = g["criteria"]
        print(f"\n{'='*90}")
        print(f"GROUP #{gid}  token ...{g['token'][-12:]}  n_rollouts={len(g['rollouts'])}  n_criteria={len(crit)}")
        print(f"{'='*90}")

        # K 次打分每条 rollout, 捕获 present map
        results: list[list[dict]] = [[] for _ in g["rollouts"]]
        tasks = [(ri, ki) for ri in range(len(g["rollouts"])) for ki in range(args.k)]

        def _do(t):
            ri, ki = t
            ro = g["rollouts"][ri]
            score, pm, err = _score_once(ro, crit, urls, args.judge_model,
                                         args.timeout, args.retry, args.max_attempts, 256)
            return ri, ki, score, pm, err

        with ThreadPoolExecutor(max_workers=args.workers) as ex:
            futs = {ex.submit(_do, t): t for t in tasks}
            for f in as_completed(futs):
                ri, ki, score, pm, err = f.result()
                if score is not None:
                    results[ri].append({"k": ki, "score": score, "present": pm or {}})
        # 排序 by k
        for ri in range(len(results)):
            results[ri].sort(key=lambda x: x["k"])

        # 找翻转的 criterion
        flip_cis = []
        for ci in range(1, len(crit) + 1):
            flip_rollouts = 0
            seen = 0
            for ri in range(len(g["rollouts"])):
                vals = []
                for r in results[ri]:
                    pm = r.get("present") or {}
                    if ci in pm:
                        vals.append(int(pm[ci]))
                if vals:
                    seen += 1
                    if len(set(vals)) > 1:
                        flip_rollouts += 1
            fr = flip_rollouts / seen if seen else 0
            if fr >= args.flip_thresh:
                flip_cis.append((ci, fr, seen, flip_rollouts))

        flip_cis.sort(key=lambda x: -x[1])
        print(f"\n翻转 criterion(flip>={args.flip_thresh:.0%}): {len(flip_cis)} 条")
        for ci, fr, seen, fr_n in flip_cis:
            c = crit[ci - 1]
            print(f"\n--- criterion c{ci} w={c.get('weight')} flip={fr:.0%} ({fr_n}/{seen} rollout 翻) ---")
            print(f"    原文: {c.get('criterion')}")
            for ri in range(len(g["rollouts"])):
                ro = g["rollouts"][ri]
                cot = _normalize_cot(_extract_turn1_cot(ro["output"], ro["options_prompt"]))
                votes = []
                for r in results[ri]:
                    pm = r.get("present") or {}
                    votes.append("P" if pm.get(ci) == 1 else ("N" if pm.get(ci) == 0 else "?"))
                flipped = " [FLIP]" if len(set(v for v in votes if v != "?")) > 1 else ""
                # CoT 片段: 找跟 criterion 关键词相关的句子
                kw = re.findall(r"[a-z]+", c.get("criterion", "").lower())
                kw = [w for w in kw if len(w) > 4 and w not in ("the","that","this","does","not","with","from","vehicle","cot")]
                snip = cot[:400].replace("\n", " ")
                print(f"    rollout#{ri+1} votes={''.join(votes)}{flipped}  score={statistics.mean([r['score'] for r in results[ri]]):.2f}")
                print(f"      CoT 片段: {snip}...")
        # 也打印该 group 的 rollout 均值(对照信号)
        print(f"\n  [对照] rollout rubric 均值: {[round(statistics.mean([r['score'] for r in results[ri]]),2) if results[ri] else None for ri in range(len(g['rollouts']))]}")


import statistics
if __name__ == "__main__":
    main()
