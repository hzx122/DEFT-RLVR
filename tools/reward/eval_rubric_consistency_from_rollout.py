#!/usr/bin/env python3
"""用真实 rollout CoT 端到端验 per-question rubric 一致性(判 rubric prompt 质量)。

流程(每条 rollout 样本):
1. token join RL frames_all 数据拿 frame_paths/options_prompt/oracle/prompt(rollout 的
   extra_info 是空的, 只有 gts.token, 必须从原 RL 数据回 join)。
2. 调 judge 给问题生成 rubric criteria(复用 annotate._build_annotator_messages/_parse_criteria,
   参数 temp0.3/top_p0.9/max_tokens1024/enable_thinking=False = annotate _annotate_one 默认)。
3. 从 rollout output 提取 turn-1 CoT(复用 reward._extract_turn1_cot/_normalize_cot, 与训练
   reward 逐字同逻辑, 保证验的就是训时用的 CoT)。
4. 调 judge 用 perquestion grader 给 CoT 打分(复用 reward._build_grader_messages/_parse_grader/
   _aggregate_rubric, 参数 temp1.0/top_p0.7/max_tokens256 = reward grader 默认), 重复 K 次。
5. 报告: 每条 rubric 分数 span/std, per-criteria flip 率, correct vs wrong 对比。

判质量口径(对照 docs §10.3): perquestion span 应 << legacy 4 轴 v4 的 0.11; per-criteria
flip 应近 0(机械 presence 判定, 不应翻转)。correct×rubric 在 wrong 行(correct=0)应恒 0
(anti-hacking 闸门)。

复用优先(CLAUDE.md): 生成/打分/judge HTTP 全走现成函数, 本脚本只编排+统计, 不重写。
"""
from __future__ import annotations

import argparse
import json
import statistics
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from tools.reward.judge_client import chat_with_retry, parse_judge_urls  # noqa: E402
from tools.data_pipeline.annotate_rubrics_for_rl_data import (  # noqa: E402
    _annotate_one,
)
from tools.reward.causal_mcq_reward import (  # noqa: E402
    _extract_turn1_cot,
    _normalize_cot,
    _build_grader_messages,
    _parse_grader,
    _aggregate_rubric,
    _build_judge_messages,
    _parse_rubric,
    _rubric_weights,
    RUBRIC_AXES,
)


def _load_rl_index(rl_files: list[str]) -> dict[str, dict]:
    """token -> RL record(含 extra_info.frame_paths/options_prompt/oracle/prompt)。"""
    idx: dict[str, dict] = {}
    for p in rl_files:
        for ln in open(p, encoding="utf-8"):
            if not ln.strip():
                continue
            r = json.loads(ln)
            ei = r.get("extra_info") or {}
            t = str(ei.get("token") or "")
            if t:
                idx[t] = r
    return idx


def _load_rollout_samples(rollout_files: list[str], rl_index: dict[str, dict], n: int) -> list[dict]:
    """取 n 条 rollout(与 RL 数据 join 成评测样本)。优先 correct/wrong 都覆盖。"""
    out: list[dict] = []
    for fp in rollout_files:
        for ln in open(fp, encoding="utf-8"):
            if not ln.strip():
                continue
            r = json.loads(ln)
            tok = str((r.get("gts") or {}).get("token") or "")
            if tok not in rl_index:
                continue
            rl = rl_index[tok]
            ei = rl.get("extra_info") or {}
            out.append({
                "token": tok,
                "rl_record": rl,
                "output": r.get("output") or "",
                "oracle": str(r.get("oracle_letter") or ei.get("oracle_letter") or ""),
                "parsed": str(r.get("parsed_letter") or ""),
                "correct": int(r.get("correct") or 0),
                "options_prompt": str(ei.get("options_prompt") or ""),
                "frame_paths": ei.get("frame_paths") or [],
            })
            if len(out) >= max(n * 3, n):  # 多收点再均衡抽样
                break
        if len(out) >= max(n * 3, n):
            break
    # 均衡抽 correct/wrong
    corr = [x for x in out if x["correct"] == 1]
    wrong = [x for x in out if x["correct"] == 0]
    pick: list[dict] = []
    half = n // 2
    pick += corr[:half]
    pick += wrong[: half + (n - half - len(corr[:half]))]  # 凑满 n
    return pick[:n] if len(pick) >= n else pick + out[: n - len(pick)]


def _gen_criteria(sample: dict, urls: list[str], model: str, timeout: float,
                  retry: float, max_attempts: int) -> tuple[list[dict[str, Any]] | None, str]:
    """复用 annotate._annotate_one 生成 criteria(参数与离线标注逐字一致)。"""
    _tok, criteria, err = _annotate_one(
        sample["rl_record"], urls, model, timeout, retry, max_attempts
    )
    return criteria, err


def _score_once(sample: dict, criteria: list[dict[str, Any]], urls: list[str], model: str,
                timeout: float, retry: float, max_attempts: int, max_tokens: int,
                mode: str = "perquestion"
                ) -> tuple[float | None, dict | None, str]:
    """复用 reward grader/judge 函数打一次分; 返回 (rubric_score, present_map_or_axes, err)。

    perquestion: present_map={i:0|1}, score=_aggregate_rubric(Eq4)。
    legacy: axes={axis:0|1}, score=Σ(w·axis)(权重归一, 与 reward legacy 逐字一致)。
    """
    cot = _normalize_cot(
        _extract_turn1_cot(sample["output"], sample["options_prompt"])
    )
    if mode == "legacy":
        payload = {
            "model": model,
            "messages": _build_judge_messages(sample["frame_paths"], cot),
            "temperature": 1.0,
            "top_p": 0.7,
            "max_tokens": 128,
            "stream": False,
            "chat_template_kwargs": {"enable_thinking": False},
        }
        axes, err = chat_with_retry(
            urls, payload,
            timeout=timeout, retry_interval=retry, max_attempts=max_attempts,
            parse_fn=_parse_rubric,
            tag="judge[legacy]",
            log_fn=lambda m: None,
        )
        if axes is None:
            return None, None, err
        ws = _rubric_weights()
        score = float(sum(w * axes[ax] for w, ax in zip(ws, RUBRIC_AXES)))
        return score, axes, ""
    # perquestion
    payload = {
        "model": model,
        "messages": _build_grader_messages(sample["frame_paths"], cot, criteria),
        "temperature": 1.0,
        "top_p": 0.7,
        "max_tokens": max_tokens,
        "stream": False,
        "chat_template_kwargs": {"enable_thinking": False},
    }
    pm, err = chat_with_retry(
        urls, payload,
        timeout=timeout, retry_interval=retry, max_attempts=max_attempts,
        parse_fn=lambda txt: _parse_grader(txt, criteria),
        tag="grader",
        log_fn=lambda m: None,  # 评测不打终端日志, 静默
    )
    if pm is None:
        return None, None, err
    return _aggregate_rubric(criteria, pm), pm, ""


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--rollout-dir", required=True,
                    help="verl rollout 日志目录(含 <step>.jsonl)")
    ap.add_argument("--rl-files", nargs="+", required=True,
                    help="RL frames_all jsonl(train+val, 用于 token→frame_paths/options join)")
    ap.add_argument("--judge-urls", default="")
    ap.add_argument("--judge-model", default="default")
    ap.add_argument("--n", type=int, default=10, help="评测样本数(尽量 correct/wrong 各半)")
    ap.add_argument("--k", type=int, default=5, help="每条样本重复打分次数(看一致性)")
    ap.add_argument("--workers", type=int, default=4, help="并发(小批量, 不过载 judge)")
    ap.add_argument("--timeout", type=float, default=120.0)
    ap.add_argument("--retry", type=float, default=2.0)
    ap.add_argument("--max-attempts", type=int, default=5)
    ap.add_argument("--grader-max-tokens", type=int, default=256)
    ap.add_argument("--steps", nargs="+", type=int, default=None,
                    help="只用指定 step 的 rollout 文件; 默认全部")
    ap.add_argument("--criteria-cache", default=None,
                    help="criteria 缓存 json(token->criteria); 有则跳过生成阶段, 省重跑成本")
    ap.add_argument("--mode", choices=["perquestion", "legacy"], default="perquestion",
                    help="perquestion=每题定制 criteria(需生成); legacy=静态 4 轴(GROUNDING/NO_"
                    "HALLUCINATION/SPECIFICITY/COHERENCE), 不需生成, 看每轴一致性")
    args = ap.parse_args()

    urls = parse_judge_urls(args.judge_urls)
    if not urls:
        raise SystemExit("ERROR: --judge-urls 必须提供")

    rl_index = _load_rl_index(args.rl_files)
    print(f"RL token index: {len(rl_index)}", flush=True)

    rdir = Path(args.rollout_dir)
    files = sorted(rdir.glob("*.jsonl"), key=lambda p: int(p.stem) if p.stem.isdigit() else 0)
    if args.steps:
        files = [f for f in files if int(f.stem) in args.steps]
    print(f"rollout files: {len(files)}", flush=True)
    if not files:
        raise SystemExit("ERROR: 无 rollout 文件")

    samples = _load_rollout_samples([str(f) for f in files], rl_index, args.n)
    print(f"samples: {len(samples)} (correct={sum(s['correct'] for s in samples)} "
          f"wrong={sum(1 for s in samples if not s['correct'])})", flush=True)
    if not samples:
        raise SystemExit("ERROR: 无可 join 样本(token 不匹配?)")

    # 阶段1: 逐条生成 criteria(仅 perquestion 模式需要; legacy 跳过)
    if args.mode == "legacy":
        for s in samples:
            s["criteria"] = []
            s["gen_err"] = ""
        gen_ok = samples
        gen_fail: list = []
        print("\n== 阶段1: legacy 4 轴, 无需生成 criteria ==", flush=True)
    else:
        # 阶段1: 逐条生成 criteria(串行小批量, 不过载 judge); 命中缓存则跳过
        cache: dict[str, list] = {}
        if args.criteria_cache and Path(args.criteria_cache).exists():
            cache = json.loads(Path(args.criteria_cache).read_text(encoding="utf-8"))
            print(f"loaded criteria cache: {len(cache)} tokens", flush=True)
        print("\n== 阶段1: 生成 rubric criteria ==", flush=True)
        t0 = time.time()
        n_gen = 0
        for i, s in enumerate(samples):
            if s["token"] in cache:
                s["criteria"] = cache[s["token"]]
                s["gen_err"] = ""
                continue
            crit, err = _gen_criteria(s, urls, args.judge_model, args.timeout, args.retry, args.max_attempts)
            s["criteria"] = crit or []
            s["gen_err"] = err
            cache[s["token"]] = s["criteria"]
            n_gen += 1
            if (n_gen) % 5 == 0 or i + 1 == len(samples):
                el = time.time() - t0
                print(f"  gen {n_gen}/{len(samples) - (i+1-n_gen)} ({(n_gen)/el:.2f}/s, {el:.0f}s)", flush=True)
        if args.criteria_cache:
            Path(args.criteria_cache).write_text(json.dumps(cache, ensure_ascii=False), encoding="utf-8")
            print(f"saved criteria cache: {len(cache)} tokens -> {args.criteria_cache}", flush=True)
        gen_ok = [s for s in samples if s["criteria"]]
        gen_fail = [s for s in samples if not s["criteria"]]
        print(f"gen ok={len(gen_ok)} fail={len(gen_fail)}", flush=True)

    # 阶段2: 每条 K 次打分(并发=workers, 小批量)
    print(f"\n== 阶段2: 每条 K={args.k} 次打分(workers={args.workers}) ==", flush=True)
    t0 = time.time()
    tasks = []  # (sample_idx, k_idx)
    for si, s in enumerate(gen_ok):
        for ki in range(args.k):
            tasks.append((si, ki))

    def _do(task):
        si, ki = task
        s = gen_ok[si]
        score, pm, err = _score_once(s, s["criteria"], urls, args.judge_model,
                                     args.timeout, args.retry, args.max_attempts,
                                     args.grader_max_tokens, args.mode)
        return si, ki, score, pm, err

    results: dict[int, list] = {si: [] for si in range(len(gen_ok))}
    n_done = 0
    with ThreadPoolExecutor(max_workers=args.workers) as ex:
        futs = {ex.submit(_do, t): t for t in tasks}
        for f in as_completed(futs):
            si, ki, score, pm, err = f.result()
            results[si].append({"k": ki, "score": score, "present": pm, "err": err})
            n_done += 1
            if n_done % 10 == 0 or n_done == len(tasks):
                el = time.time() - t0
                print(f"  score {n_done}/{len(tasks)} ({n_done/el:.2f}/s, {el:.0f}s)", flush=True)

    # 阶段3: 统计一致性
    print(f"\n== 阶段3: 一致性统计 ==", flush=True)
    print(f"参照: legacy 4 轴 v4 span mean≈0.11; perquestion 应 << 此值; per-criteria flip 应近 0\n", flush=True)
    all_spans: list[float] = []
    all_scores: list[float] = []
    flip_total = 0
    flip_criteria_total = 0
    n_criteria_total = 0
    # legacy 模式: per-axis 翻转统计(每轴在所有样本×K 里的翻转次数 + PRESENT/NOT_PRESENT 分布)
    axis_flip: dict[str, int] = {ax: 0 for ax in RUBRIC_AXES}
    axis_seen: dict[str, int] = {ax: 0 for ax in RUBRIC_AXES}
    axis_present_cnt: dict[str, int] = {ax: 0 for ax in RUBRIC_AXES}
    axis_total_cnt: dict[str, int] = {ax: 0 for ax in RUBRIC_AXES}
    print(f"{'#':>3} {'corr':>4} {'oracle':>6} {'parsed':>6} {'n_cr':>4} {'mean':>6} {'std':>6} {'span':>6} {'flip%':>6}  detail")
    for si, s in enumerate(gen_ok):
        rs = results[si]
        scores = [r["score"] for r in rs if r["score"] is not None]
        n_ok = len(scores)
        crit = s["criteria"]
        n_flip_crit = 0
        n_crit_seen = 0
        if args.mode == "legacy":
            # per-axis: 该轴在该样本的 K 次里是否既出 0 又出 1
            for ax in RUBRIC_AXES:
                vals = set()
                for r in rs:
                    pm = r["present"]
                    if pm and ax in pm:
                        vals.add(pm[ax])
                        axis_total_cnt[ax] += 1
                        if pm[ax] == 1:
                            axis_present_cnt[ax] += 1
                if vals:
                    axis_seen[ax] += 1
                    if len(vals) > 1:
                        axis_flip[ax] += 1
                        n_flip_crit += 1  # 该样本的翻轴数
            n_crit_seen = sum(1 for ax in RUBRIC_AXES if any(ax in (r["present"] or {}) for r in rs))
            flip_criteria_total += n_crit_seen
            n_criteria_total += 4
        else:
            for ci in range(1, len(crit) + 1):
                vals = set()
                for r in rs:
                    pm = r["present"]
                    if pm and ci in pm:
                        vals.add(pm[ci])
                if len(vals) >= 1:
                    n_crit_seen += 1
                    if len(vals) > 1:
                        n_flip_crit += 1
            flip_criteria_total += n_crit_seen
            n_criteria_total += len(crit)
        flip_total += n_flip_crit
        if n_ok:
            mean = statistics.mean(scores)
            std = statistics.pstdev(scores) if n_ok > 1 else 0.0
            span = max(scores) - min(scores)
            all_spans.append(span)
            all_scores.extend(scores)
        else:
            mean = std = span = float("nan")
        flip_pct = 100.0 * n_flip_crit / n_crit_seen if n_crit_seen else 0.0
        flag = "" if (n_ok and span <= 0.11) else "  ⚠ span>0.11"
        print(f"{si+1:>3} {s['correct']:>4} {s['oracle']:>6} {s['parsed']:>6} "
              f"{len(crit):>4} {mean:>6.3f} {std:>6.3f} {span:>6.3f} {flip_pct:>5.1f}%{flag}")

    print(flush=True)
    if all_spans:
        print(f"== 汇总(跨 {len(all_spans)} 条样本, {len(all_scores)} 次打分) ==")
        print(f"  rubric 分数 span: mean={statistics.mean(all_spans):.3f} "
              f"max={max(all_spans):.3f}  span==0 占比={sum(1 for x in all_spans if x==0)/len(all_spans)*100:.0f}%")
        print(f"  rubric 分数 mean(全): {statistics.mean(all_scores):.3f}")
        print(f"  per-criteria flip: {flip_total}/{flip_criteria_total} = "
              f"{100.0*flip_total/flip_criteria_total:.1f}% (跨 {n_criteria_total} criteria, {len(all_spans)} 题)")
    # correct vs wrong(用 si 直接索引, 避免 O(n²) index 查找)
    corr_scores: list[float] = []
    wrong_scores: list[float] = []
    for si, s in enumerate(gen_ok):
        for r in results[si]:
            if r["score"] is not None:
                (corr_scores if s["correct"] == 1 else wrong_scores).append(r["score"])
    if corr_scores:
        print(f"  correct 行 rubric mean={statistics.mean(corr_scores):.3f} (n={len(corr_scores)})")
    if wrong_scores:
        print(f"  wrong   行 rubric mean={statistics.mean(wrong_scores):.3f} (n={len(wrong_scores)})")
    if gen_fail:
        print(f"  ⚠ {len(gen_fail)} 条 criteria 生成失败(不参与打分)")

    # legacy: per-axis 一致性汇总(各轴翻转率 + PRESENT 率, 看哪个轴不稳)
    if args.mode == "legacy":
        print(f"\n== legacy 4 轴 per-axis 一致性 ==", flush=True)
        print(f"{'axis':<20} {'flip/seen':>10} {'flip%':>7} {'present率':>10} {'n':>5}")
        for ax in RUBRIC_AXES:
            fl = axis_flip[ax]
            sn = axis_seen[ax]
            pres = axis_present_cnt[ax]
            tot = axis_total_cnt[ax]
            print(f"{ax:<20} {fl}/{sn:>7} {100.0*fl/sn if sn else 0:>6.1f}% "
                  f"{100.0*pres/tot if tot else 0:>9.1f}% {tot:>5}")

    # 阶段4: case 复盘(perquestion=每条 criterion K 次投票; legacy=每轴 K 次投票)
    if args.mode == "legacy":
        print(f"\n== 阶段4: case 复盘(每轴 K 次投票, P=1, N=0) ==", flush=True)
        print("标记: [FLIP]=K 次里既出现 1 又出现 0; [ok]=全一致\n", flush=True)
        for si, s in enumerate(gen_ok):
            rs = results[si]
            print(f"\n--- sample #{si+1} correct={s['correct']} oracle={s['oracle']} "
                  f"parsed={s['parsed']} ---")
            for ax in RUBRIC_AXES:
                votes = []
                for r in rs:
                    pm = r["present"]
                    if pm and ax in pm:
                        votes.append("P" if pm[ax] == 1 else "N")
                    else:
                        votes.append("?")
                flip = len(set(v for v in votes if v != "?")) > 1
                tag = "[FLIP]" if flip else "[ok]  "
                print(f"  {tag} {ax:<20} votes={''.join(votes)}")
    else:
        print(f"\n== 阶段4: case 复盘(每条 criterion K 次投票) ==", flush=True)
        print("标记: [FLIP]=K 次里既出现 PRESENT 又出现 NOT_PRESENT; [ok]=全一致\n", flush=True)
        for si, s in enumerate(gen_ok):
            crit = s["criteria"]
            rs = results[si]
            print(f"\n--- sample #{si+1} correct={s['correct']} oracle={s['oracle']} "
                  f"parsed={s['parsed']} n_criteria={len(crit)} ---")
            for ci in range(1, len(crit) + 1):
                votes = []
                for r in rs:
                    pm = r["present"]
                    if pm and ci in pm:
                        votes.append("P" if pm[ci] == 1 else "N")
                    else:
                        votes.append("?")
                flip = len(set(v for v in votes if v != "?")) > 1
                ctext = crit[ci - 1].get("criterion", "")
                w = crit[ci - 1].get("weight", 1)
                tag = "[FLIP]" if flip else "[ok]  "
                print(f"  {tag} w={w:>2} votes={''.join(votes):<8} {ctext}")


if __name__ == "__main__":
    main()
