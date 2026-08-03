#!/usr/bin/env python3
"""离线测试 rubric judge 服务(4 节点 397B vLLM)的质量与高并发时延。

复用 tools/reward/causal_mcq_reward.py 的 compute_score / _build_judge_messages /
_parse_rubric / _normalize_cot / _extract_turn1_cot(代码复用优先, 不重写清洗/解析逻辑)。

数据: rollout 日志(CausalMCQ_RL_BASE.../rollout/<step>.jsonl) 的真实学生 CoT(output 字段)
+ 按 gts.token 匹配 frames_all.jsonl 取 frame_paths / options_prompt。

子命令:
  simulate    对整步 rollout(1024 条)跑 compute_score 真实路径, 看全对组内 rubric 是否制造
              区分度(修爬升慢的前提), 报 score/correct/rubric/fallback 分布。
  quality     采样 N 条 matched 对打分, 报 parse_fail/fallback 率(验证 §13 问题 B)、四轴 YES
              分布、rubric 直方图、全 YES(rubber-stamp)比例; 可选 --temp 对比。
  variance    同输入 K 次打分, 报 rubric 稳态方差(§13 问题 A); 可选 --temp 对比。
  concurrency asyncio+aiohttp 对 4 端点发 M 并发真实调用, 报 p50/p90/p99/max 时延、QPS、
              parse_fail/错误率、各端点负载(判断 16 副本扛 512 调用/step 是否 <5% fallback)。

用法:
  python3 tools/reward/test_rubric_judge_offline.py simulate --rollout-step 1
  python3 tools/reward/test_rubric_judge_offline.py quality --n 80 --temp 1.0
  python3 tools/reward/test_rubric_judge_offline.py variance --n 12 --k 3 --temp 1.0
  python3 tools/reward/test_rubric_judge_offline.py concurrency --m 512
"""
from __future__ import annotations

import argparse
import asyncio
import json
import os
import random
import re
import statistics
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))

# 默认 4 节点 judge 端点(可被 --judge-urls / env 覆盖)
_DEFAULT_JUDGE_URLS = "${JUDGE_URLS}"

ROLL_DIR = Path(
    "${PROJECT_ROOT}/verl_run/log/CausalMCQ-RL-Qwen3VL-8B/"
    "CausalMCQ_RL_BASE_qwen3vl8b_4Node_n16_resp24576/rollout"
)
FRAMES_ALL = Path(
    "${ARTIFACT_ROOT}/causal_mcq_rl_20260626/"
    "causal_mcq_rl_5000_frames_all.jsonl"
)


def _setup_judge_env(judge_urls: str, rubric_file: str | None = None) -> None:
    """reward 模块在 import 时读 env, 必须先设。

    rubric_file 非空时切 perquestion grader(设 CAUSAL_MCQ_RUBRIC_MODE=perquestion); 为空时不设该
    env → reward 落 legacy 4 轴(默认, 行为逐字不变)。纯加法, 对不带 --rubric-file 的调用零影响。
    """
    os.environ["CAUSAL_MCQ_JUDGE_URLS"] = judge_urls
    os.environ.setdefault("CAUSAL_MCQ_JUDGE_MODEL", "default")
    os.environ.setdefault("CAUSAL_MCQ_JUDGE_TIMEOUT", "30")
    if rubric_file:
        os.environ["CAUSAL_MCQ_RUBRIC_MODE"] = "perquestion"
    else:
        os.environ.pop("CAUSAL_MCQ_RUBRIC_MODE", None)


def _load_frames_index(path: Path = FRAMES_ALL) -> dict[str, dict]:
    idx: dict[str, dict] = {}
    with open(path) as fh:
        for line in fh:
            r = json.loads(line)
            idx[r["extra_info"]["token"]] = r
    return idx


def _load_rollout(step: int) -> list[dict]:
    with open(ROLL_DIR / f"{step}.jsonl") as fh:
        return [json.loads(l) for l in fh]


def _matched_records(rollout: list[dict], frames_idx: dict[str, dict]) -> list[tuple[dict, dict]]:
    """(rollout_rec, frames_rec) 配对, 跳过未匹配。"""
    out = []
    for r in rollout:
        fr = frames_idx.get(r["gts"]["token"])
        if fr is not None:
            out.append((r, fr))
    return out


def _extra_info_from_pair(r: dict, fr: dict) -> dict:
    """构造 compute_score 期望的 extra_info(frame_paths + options_prompt + oracle + rubric_criteria)。

    rubric_criteria 仅在 rubrics jsonl 里有(否则 None); compute_score 双门禁下 None → 落 legacy,
    对不带 --rubric-file 的调用零影响。
    """
    ei = fr["extra_info"]
    return {
        "frame_paths": ei["frame_paths"],
        "options_prompt": ei.get("options_prompt", ""),
        "oracle_letter": ei.get("oracle_letter", r["gts"].get("oracle_letter")),
        "option_letters": ei.get("option_letters", r["gts"].get("option_letters")),
        "rubric_criteria": ei.get("rubric_criteria"),  # perquestion 模式用; legacy 模式忽略
    }


def _resolve_criteria(fr: dict) -> list[dict] | None:
    """从 frames_rec 取 rubric_criteria; 无则 None(走 legacy 4 轴)。"""
    c = (fr.get("extra_info") or {}).get("rubric_criteria")
    return c if c else None


def _build_test_payload(frame_paths, cot, criteria, temp: float) -> dict:
    """统一 payload 构造: criteria 非 None → perquestion grader(max_tokens 256); 否则 legacy 4 轴(128)。

    不带 --rubric-file 时 criteria 恒 None → 与今天字节级一致(legacy _build_judge_messages)。
    """
    if criteria:
        from tools.reward.causal_mcq_reward import _build_grader_messages
        msgs = _build_grader_messages(frame_paths, cot, criteria)
        max_tokens = 256
    else:
        from tools.reward.causal_mcq_reward import _build_judge_messages
        msgs = _build_judge_messages(frame_paths, cot)
        max_tokens = 128
    return {
        "model": os.environ.get("CAUSAL_MCQ_JUDGE_MODEL", "default"),
        "messages": msgs,
        "temperature": temp,
        "top_p": 0.7,  # 与 reward _call_judge 一致(RL 实际采样配置)
        "max_tokens": max_tokens,
        "stream": False,
        "chat_template_kwargs": {"enable_thinking": False},
    }


def _score_text(txt: str, criteria: list[dict] | None, legacy_weights: list[float]) -> float | None:
    """统一打分: criteria 非 None → perquestion grader(Eq4 加权); 否则 legacy 4 轴加权。

    返回 None = parse 失败(调用方记 parse_fail/触发重试)。"""
    if criteria:
        from tools.reward.causal_mcq_reward import _parse_grader, _aggregate_rubric, RUBRIC_AXES
        pm = _parse_grader(txt, criteria) if txt else None
        return _aggregate_rubric(criteria, pm) if pm else None
    from tools.reward.causal_mcq_reward import _parse_rubric, RUBRIC_AXES
    parsed = _parse_rubric(txt) if txt else None
    if not parsed:
        return None
    return sum(w * parsed[ax] for w, ax in zip(legacy_weights, RUBRIC_AXES))


def _gt_from_pair(r: dict, fr: dict) -> dict:
    g = r["gts"]
    return {
        "oracle_letter": g.get("oracle_letter", fr["extra_info"].get("oracle_letter")),
        "option_letters": g.get("option_letters", fr["extra_info"].get("option_letters")),
        "token": g.get("token"),
    }


def _pct(vals: list[float], p: float) -> float:
    if not vals:
        return float("nan")
    s = sorted(vals)
    k = (len(s) - 1) * p
    lo = int(k)
    hi = min(lo + 1, len(s) - 1)
    return s[lo] + (s[hi] - s[lo]) * (k - lo)


# ============================================================ simulate
def cmd_simulate(args: argparse.Namespace) -> None:
    from tools.reward.causal_mcq_reward import compute_score  # 复用真实路径

    frames_idx = _load_frames_index(Path(args.rubric_file) if args.rubric_file else FRAMES_ALL)
    rollout = _load_rollout(args.rollout_step)
    pairs = _matched_records(rollout, frames_idx)
    if args.limit:
        pairs = pairs[: args.limit]
    mode = "perquestion" if args.rubric_file else "legacy4axis"
    print(f"[simulate] step{args.rollout_step}: {len(rollout)} rollout -> {len(pairs)} matched "
          f"(mode={mode})")

    results = []
    t0 = time.time()
    with ThreadPoolExecutor(max_workers=args.workers) as ex:
        futs = {
            ex.submit(
                compute_score,
                r["data_source"],
                r["output"],
                _gt_from_pair(r, fr),
                _extra_info_from_pair(r, fr),
            ): r
            for r, fr in pairs
        }
        for i, fut in enumerate(as_completed(futs)):
            res = fut.result()
            res["_token"] = futs[fut]["gts"]["token"]
            results.append(res)
            if (i + 1) % 128 == 0:
                print(f"  ...{i+1}/{len(pairs)} done, elapsed {time.time()-t0:.1f}s")
    elapsed = time.time() - t0
    print(f"[simulate] {len(results)} scored in {elapsed:.1f}s "
          f"({len(results)/elapsed:.1f} call/s, {args.workers} workers)\n")

    n = len(results)
    n_correct = sum(r["mcq_correct"] for r in results)
    n_fb = sum(r["judge_fallback"] for r in results)
    rubrics = [r["cot_rubric"] for r in results if not r["judge_fallback"]]
    scores = [r["score"] for r in results]
    print("== 总体 ==")
    print(f"  mcq_correct 率: {n_correct/n:.3f} ({n_correct}/{n})")
    print(f"  judge_fallback 率: {n_fb/n:.3f} ({n_fb}/{n})  <- <5% = judge 扛得住")
    if rubrics:
        print(f"  cot_rubric(非fallback): mean={statistics.mean(rubrics):.3f} "
              f"std={statistics.stdev(rubrics):.3f} min={min(rubrics):.3f} max={max(rubrics):.3f}")
    print(f"  score(=correct*rubric): mean={statistics.mean(scores):.3f}")

    # 四轴 YES 率
    print("== 四轴 YES 率(非fallback) ==")
    for ax in ["GROUNDING", "NO_HALLUCINATION", "SPECIFICITY", "COHERENCE"]:
        vals = [r[ax] for r in results if not r["judge_fallback"]]
        print(f"  {ax:18s}: {sum(vals)/len(vals):.3f} YES" if vals else f"  {ax:18s}: n/a (全 fallback)")
    # rubric 直方图
    if rubrics:
        bins = [0, 0.3, 0.5, 0.7, 0.9, 1.001]
        h = [0] * (len(bins) - 1)
        for v in rubrics:
            for j in range(len(bins) - 1):
                if bins[j] <= v < bins[j + 1]:
                    h[j] += 1; break
        print("== rubric 直方图 ==")
        for j, c in enumerate(h):
            print(f"  [{bins[j]:.1f},{bins[j+1]:.1f}): {c}  ({c/len(rubrics):.2%})")

    # 全对组内 rubric 区分度(核心: 修爬升慢的前提)
    by_tok: dict[str, list] = {}
    for r in results:
        by_tok.setdefault(r["_token"], []).append(r)
    all_correct_groups = [grp for grp in by_tok.values() if all(x["mcq_correct"] == 1 for x in grp)]
    discrim_groups = 0
    stds = []
    for grp in all_correct_groups:
        rb = [x["cot_rubric"] for x in grp if not x["judge_fallback"]]
        if len(rb) >= 2:
            sd = statistics.stdev(rb) if len(set(rb)) > 1 else 0.0
            stds.append(sd)
            if sd > 0:
                discrim_groups += 1
    print("\n== 全对组内 rubric 区分度(GRPO advantage 来源) ==")
    print(f"  全对组数: {len(all_correct_groups)} / 总组 {len(by_tok)}")
    if stds:
        nz = [s for s in stds if s > 0]
        print(f"  有区分度(std>0)的全对组: {len(nz)}/{len(stds)} ({len(nz)/len(stds):.2%})")
        print(f"  全对组内 rubric std: mean={statistics.mean(stds):.3f} "
              f"max={max(stds):.3f}")
    # 抽样展示一个全对组内 rubric 分布
    if all_correct_groups:
        grp = max(all_correct_groups, key=lambda g: len(g))
        rb = [x["cot_rubric"] for x in grp]
        print(f"  示例全对组(token ...{grp[0]['_token'][-12:]}): "
              f"rubric={[round(x,2) for x in rb]} correct={int(grp[0]['mcq_correct'])}")

    # parse_fail 原因抽样
    fb_errs = [r["judge_error"] for r in results if r["judge_fallback"] and r.get("judge_error")]
    if fb_errs:
        from collections import Counter
        print("\n== fallback 原因 top ==")
        for err, c in Counter(fb_errs).most_common(5):
            print(f"  {c}x  {err[:160]}")


# ============================================================ quality / variance
def _post_sync(judge_urls: list[str], payload: dict, timeout: float = 30) -> tuple[str | None, str]:
    """同步 POST, 返回 (parsed_text_or_None, err)。复用 _parse_rubric 在调用方。"""
    import requests
    err = ""
    for url in judge_urls[:]:  # 每个 url 试一次
        try:
            r = requests.post(f"{url.rstrip('/')}/v1/chat/completions", json=payload, timeout=timeout)
            if r.status_code == 200:
                txt = (r.json().get("choices") or [{}])[0].get("message", {}).get("content", "")
                return txt, ""
            err = f"http {r.status_code}: {r.text[:150]}"
        except Exception as e:
            err = f"{type(e).__name__}: {e}"
    return None, err


def _clean_turn1_only(solution_str: str, options_prompt: str) -> str:
    """实验用: 比 reward 真实路径更激进地隔离 turn-1(剥 user/assistant/turn-2/FINAL_CHOICE)。

    reward 的 _extract_turn1_cot 因 replace(options_prompt) 把 PART2 标记一起删, 导致后续
    split 不触发, turn-2 推理+FINAL_CHOICE 残留。这里显式按 'user'/'assistant' 角色标记截断,
    只留 turn-1 plan body, 用来对比验证「残留触发散文 parse_fail」假设。
    """
    from tools.reward.causal_mcq_reward import _extract_turn1_cot, _normalize_cot
    t = _extract_turn1_cot(solution_str, options_prompt)
    # 显式在注入的 turn-2 角色标记前截断(reward 没做这步)
    for marker in ("\nuser\n", "\nassistant\n", "user\n", "assistant\n"):
        if marker in t:
            t = t.split(marker, 1)[0]
    t = _normalize_cot(t)
    t = re.sub(r"(?im)^.*FINAL_CHOICE.*$", "", t)
    return re.sub(r"\n{3,}", "\n\n", t).strip()


def _build_payload(frame_paths, cot, temp: float, max_tokens: int = 128) -> dict:
    from tools.reward.causal_mcq_reward import _build_judge_messages
    return {
        "model": os.environ.get("CAUSAL_MCQ_JUDGE_MODEL", "default"),
        "messages": _build_judge_messages(frame_paths, cot),
        "temperature": temp,
        "top_p": 0.7,  # 与 reward _call_judge 一致(RL 实际采样配置), 原 0.95 不反映 RL
        "max_tokens": max_tokens,
        "stream": False,
        "chat_template_kwargs": {"enable_thinking": False},
    }


def cmd_quality(args: argparse.Namespace) -> None:
    from tools.reward.causal_mcq_reward import (
        _extract_turn1_cot, _normalize_cot, _rubric_weights, RUBRIC_AXES,
    )

    frames_idx = _load_frames_index(Path(args.rubric_file) if args.rubric_file else FRAMES_ALL)
    # 跨多个 step 采样以增加多样性
    steps = args.steps or [1, 50, 100]
    pairs = []
    for s in steps:
        pairs += _matched_records(_load_rollout(s), frames_idx)
    random.seed(0)
    random.shuffle(pairs)
    pairs = pairs[: args.n]
    mode = "perquestion" if args.rubric_file else "legacy4axis"
    print(f"[quality] {len(pairs)} samples from steps {steps}, temp={args.temp}, "
          f"clean_turn1={args.clean_turn1} mode={mode}")

    judge_urls = [f"http://{u}" if not u.startswith("http") else u for u in
                  os.environ["CAUSAL_MCQ_JUDGE_URLS"].split(",")]
    weights = _rubric_weights()

    def _one(idx_item):
        i, (r, fr) = idx_item
        op = fr["extra_info"].get("options_prompt", "")
        cot = _clean_turn1_only(r["output"], op) if args.clean_turn1 \
            else _normalize_cot(_extract_turn1_cot(r["output"], op))
        criteria = _resolve_criteria(fr)
        payload = _build_test_payload(fr["extra_info"]["frame_paths"], cot, criteria, args.temp)
        txt, err = _post_sync(judge_urls, payload)
        if criteria:
            from tools.reward.causal_mcq_reward import _parse_grader, _aggregate_rubric
            pm = _parse_grader(txt, criteria) if txt else None
            rubric = _aggregate_rubric(criteria, pm) if pm else None
            parsed = pm
        else:
            from tools.reward.causal_mcq_reward import _parse_rubric
            parsed = _parse_rubric(txt) if txt else None
            rubric = (sum(w * parsed[ax] for w, ax in zip(weights, RUBRIC_AXES))
                      if parsed else None)
        if parsed is not None:
            cat = "ok"
        elif err and "exceeds" in err and "maximum" in err:
            cat = "too_long_400"
        elif err and ("Timeout" in err or "timed out" in err):
            cat = "timeout"
        elif err and err.startswith("http"):
            cat = "http_err"
        elif txt:
            cat = "prose_not_format"
        else:
            cat = "other"
        return {"parsed": parsed, "rubric": rubric, "txt": txt, "err": err,
                "cat": cat, "cot_len": len(cot), "token": r["gts"]["token"],
                "criteria": criteria}

    recs = []
    t0 = time.time()
    with ThreadPoolExecutor(max_workers=args.workers) as ex:
        for i, res in enumerate(ex.map(_one, list(enumerate(pairs)))):
            recs.append(res)
            if (i + 1) % 20 == 0:
                print(f"  ...{i+1}/{len(pairs)} (elapsed {time.time()-t0:.1f}s)")
    print(f"[quality] {len(recs)} done in {time.time()-t0:.1f}s "
          f"({len(recs)/(time.time()-t0):.2f} call/s)\n")

    n = len(recs)
    from collections import Counter
    cat_c = Counter(x["cat"] for x in recs)
    n_ok = cat_c.get("ok", 0)
    print(f"== 解析成功率(问题B: parse_fail) ==")
    print(f"  parse_ok: {n_ok}/{n} = {n_ok/n:.2%}")
    print(f"  失败分类:")
    for cat, c in cat_c.most_common():
        print(f"    {cat:20s}: {c}  ({c/n:.2%})")
    # 各类典型样例
    for cat in ["too_long_400", "prose_not_format", "timeout", "http_err", "other"]:
        ex = next((x for x in recs if x["cat"] == cat), None)
        if ex:
            print(f"  [{cat} 样例] err={ex['err'][:100]!r} txt={(ex['txt'] or '')[:140]!r}")

    print("\n== 轴/present 率(成功解析) ==")
    if any(x["criteria"] for x in recs):
        # perquestion: 报 mean present 率(所有 criteria 的 PRESENT 占比)
        all_present = []
        for x in recs:
            if x["parsed"] and isinstance(x["parsed"], dict):
                all_present.extend(x["parsed"].values())
        if all_present:
            print(f"  mean present 率: {sum(all_present)/len(all_present):.3f} "
                  f"({sum(all_present)}/{len(all_present)})")
        # per-criteria 命中率(平均每个题号)
        n_crit = max((len(x["parsed"]) for x in recs if x["parsed"] and isinstance(x["parsed"], dict)), default=0)
        for i in range(1, n_crit + 1):
            vals = [x["parsed"][i] for x in recs if x["parsed"] and isinstance(x["parsed"], dict) and i in x["parsed"]]
            if vals:
                print(f"  criterion {i:2d}: {sum(vals)/len(vals):.3f} PRESENT ({sum(vals)}/{len(vals)})")
    else:
        for ax in RUBRIC_AXES:
            vals = [x["parsed"][ax] for x in recs if x["parsed"]]
            print(f"  {ax:18s}: {sum(vals)/len(vals):.3f} YES" if vals else f"  {ax}: n/a")

    rubrics = [x["rubric"] for x in recs if x["rubric"] is not None]
    if rubrics:
        print(f"\n== rubric 分布 ==")
        print(f"  mean={statistics.mean(rubrics):.3f} std={statistics.stdev(rubrics):.3f} "
              f"min={min(rubrics):.3f} max={max(rubrics):.3f}")
        n_all_yes = sum(1 for v in rubrics if v == 1.0)
        print(f"  全 YES(rubber-stamp) 比例: {n_all_yes}/{len(rubrics)} = {n_all_yes/len(rubrics):.2%}")
        bins = [0, 0.3, 0.5, 0.7, 0.9, 1.001]
        h = [0] * (len(bins) - 1)
        for v in rubrics:
            for j in range(len(bins) - 1):
                if bins[j] <= v < bins[j + 1]:
                    h[j] += 1; break
        for j, c in enumerate(h):
            print(f"  [{bins[j]:.1f},{bins[j+1]:.1f}): {c}  ({c/len(rubrics):.2%})")

    # 抽样原始返回(看格式是否干净)
    print("\n== judge 原始返回抽样(前3条) ==")
    for x in recs[:3]:
        print(f"  txt={(x['txt'] or '')[:200]!r}")


def cmd_variance(args: argparse.Namespace) -> None:
    from tools.reward.causal_mcq_reward import (
        _extract_turn1_cot, _normalize_cot, _rubric_weights, RUBRIC_AXES,
    )
    frames_idx = _load_frames_index(Path(args.rubric_file) if args.rubric_file else FRAMES_ALL)
    pairs = _matched_records(_load_rollout(1), frames_idx)
    random.seed(1)
    random.shuffle(pairs)
    pairs = pairs[: args.n]
    judge_urls = [f"http://{u}" if not u.startswith("http") else u for u in
                  os.environ["CAUSAL_MCQ_JUDGE_URLS"].split(",")]
    weights = _rubric_weights()
    mode = "perquestion" if args.rubric_file else "legacy4axis"
    print(f"[variance] {len(pairs)} inputs × {args.k} repeats, temp={args.temp} mode={mode}")

    per_input: list[list[float]] = []
    for i, (r, fr) in enumerate(pairs):
        op = fr["extra_info"].get("options_prompt", "")
        cot = _clean_turn1_only(r["output"], op) if args.clean_turn1 \
            else _normalize_cot(_extract_turn1_cot(r["output"], op))
        criteria = _resolve_criteria(fr)
        payload = _build_test_payload(fr["extra_info"]["frame_paths"], cot, criteria, args.temp)
        rubs = []
        for _ in range(args.k):
            txt, err = _post_sync(judge_urls, payload)
            rubs.append(_score_text(txt, criteria, weights))
        per_input.append(rubs)
        if (i + 1) % 5 == 0:
            print(f"  ...{i+1}/{len(pairs)}")
    print()
    stable = 0
    spans = []
    for rubs in per_input:
        ok = [v for v in rubs if v is not None]
        if len(ok) >= 2:
            spans.append(max(ok) - min(ok))
            if max(ok) - min(ok) == 0:
                stable += 1
    print(f"== 同输入 {args.k} 次方差(问题A) ==")
    if spans:
        print(f"  完全稳定(span=0)的输入: {stable}/{len(spans)} = {stable/len(spans):.2%}")
        print(f"  rubric span(max-min): mean={statistics.mean(spans):.3f} "
              f"max={max(spans):.3f}")
    print("  逐输入 rubric 序列:")
    for i, rubs in enumerate(per_input):
        print(f"    [{i}] {[round(v,2) if v is not None else None for v in rubs]}")


# ============================================================ concurrency
async def _async_post(session, url: str, payload: dict, timeout: float = 30):
    t0 = time.time()
    try:
        async with session.post(f"{url.rstrip('/')}/v1/chat/completions",
                                json=payload, timeout=timeout) as r:
            dt = time.time() - t0
            if r.status == 200:
                data = await r.json()
                txt = (data.get("choices") or [{}])[0].get("message", {}).get("content", "")
                return dt, txt, None, url
            txt = await r.text()
            return dt, None, f"http {r.status}:{txt[:120]}", url
    except Exception as e:
        return time.time() - t0, None, f"{type(e).__name__}:{e}", url


def cmd_concurrency(args: argparse.Namespace) -> None:
    import aiohttp
    from tools.reward.causal_mcq_reward import (
        _extract_turn1_cot, _normalize_cot, _build_judge_messages, _parse_rubric,
    )
    frames_idx = _load_frames_index()
    # 采样构建 payload 池(真实 CoT + 9 图)
    pairs = []
    for s in (1, 50, 100):
        pairs += _matched_records(_load_rollout(s), frames_idx)
    random.seed(2)
    random.shuffle(pairs)
    payloads = []
    for r, fr in pairs:
        op = fr["extra_info"].get("options_prompt", "")
        cot = _clean_turn1_only(r["output"], op) if args.clean_turn1 \
            else _normalize_cot(_extract_turn1_cot(r["output"], op))
        payloads.append({
            "model": os.environ.get("CAUSAL_MCQ_JUDGE_MODEL", "default"),
            "messages": _build_judge_messages(fr["extra_info"]["frame_paths"], cot),
            "temperature": args.temp, "top_p": 0.95, "max_tokens": 128, "stream": False,
            "chat_template_kwargs": {"enable_thinking": False},
        })
    # 复制到 m 个
    m = args.m
    calls = [payloads[i % len(payloads)] for i in range(m)]
    judge_urls = [u if u.startswith("http") else f"http://{u}" for u in
                  os.environ["CAUSAL_MCQ_JUDGE_URLS"].split(",")]
    print(f"[concurrency] firing {m} concurrent calls across {len(judge_urls)} endpoints, "
          f"temp={args.temp}")

    async def run():
        connector = aiohttp.TCPConnector(limit=0, limit_per_host=0)
        async with aiohttp.ClientSession(connector=connector) as session:
            t0 = time.time()
            tasks = []
            for i, p in enumerate(calls):
                url = judge_urls[i % len(judge_urls)]
                tasks.append(_async_post(session, url, p, timeout=60))
            results = await asyncio.gather(*tasks)
            wall = time.time() - t0
        return results, wall

    results, wall = asyncio.run(run())
    lats = [r[0] for r in results]
    txts = [r[1] for r in results]
    errs = [r[2] for r in results]
    urls_hit = [r[3] for r in results]

    n_ok = sum(1 for t in txts if t is not None)
    n_parse_ok = sum(1 for t in txts if t and _parse_rubric(t) is not None)
    print(f"\n== 并发 {m} 结果 ==")
    print(f"  wall time: {wall:.2f}s   吞吐: {m/wall:.1f} call/s")
    print(f"  HTTP 200: {n_ok}/{m} = {n_ok/m:.2%}")
    print(f"  parse_ok(四轴齐): {n_parse_ok}/{m} = {n_parse_ok/m:.2%}  <- 即 RL 的非fallback率")
    print(f"  错误/超时: {sum(1 for e in errs if e)}/{m}")
    if lats:
        print(f"  时延(s): p50={_pct(lats,.5):.2f} p90={_pct(lats,.9):.2f} "
              f"p99={_pct(lats,.99):.2f} max={max(lats):.2f} mean={statistics.mean(lats):.2f}")
    # 各端点负载
    from collections import Counter
    print("  各端点调用数:", dict(Counter(urls_hit)))
    # 错误 top
    err_c = Counter(e for e in errs if e)
    if err_c:
        print("  错误 top:")
        for e, c in err_c.most_common(5):
            print(f"    {c}x  {e[:120]}")
    # 判断
    fb_rate = 1 - n_parse_ok / m
    print(f"\n  >> 估计 fallback 率 ~{fb_rate:.1%} (RL 每步 512 调用; <5%=OK, >5%=judge 饱和需扩节点)")


# ============================================================ rlstorm
async def _storm_task(session, url, payload, per_timeout, retry_interval, max_attempts, idx, out,
                      parse_fn):
    """单条请求: 不断重试(2s 间隔)直到拿到 rubric 分数或撞 max_attempts。

    parse_fn(txt) 非 None 即成功(legacy=_parse_rubric; perquestion=_parse_grader 闭包绑 criteria)。
    """
    import aiohttp
    t0 = time.time()
    attempts = 0
    last_err = ""
    for _ in range(max_attempts):
        attempts += 1
        try:
            async with session.post(f"{url.rstrip('/')}/v1/chat/completions",
                                    json=payload,
                                    timeout=aiohttp.ClientTimeout(total=per_timeout)) as r:
                if r.status == 200:
                    data = await r.json()
                    txt = (data.get("choices") or [{}])[0].get("message", {}).get("content", "")
                    if parse_fn(txt) is not None:
                        out[idx] = {"ok": True, "attempts": attempts, "lat": time.time() - t0}
                        return
                    last_err = "parse_fail"
                else:
                    body = await r.text()
                    last_err = f"http{r.status}:{body[:60]}"
        except (Exception, asyncio.CancelledError, asyncio.TimeoutError) as e:
            # CancelledError 是 BaseException, 单独列; body 读取超时时 __aexit__ 会抛它, 必须吞掉否则 gather 级联取消
            last_err = type(e).__name__
        await asyncio.sleep(retry_interval)
    out[idx] = {"ok": False, "attempts": attempts, "lat": time.time() - t0, "err": last_err}


def cmd_rlstorm(args: argparse.Namespace) -> None:
    """模拟 RL 一次性发 N 个并发 judge 请求, 每条 2s 间隔重试直到全拿到 rubric, 报总耗时。"""
    import aiohttp
    from tools.reward.causal_mcq_reward import (
        _extract_turn1_cot, _normalize_cot, _parse_rubric,
    )
    frames_idx = _load_frames_index(Path(args.rubric_file) if args.rubric_file else FRAMES_ALL)
    pairs = _matched_records(_load_rollout(args.rollout_step), frames_idx)
    m = args.m if args.m else len(pairs)
    pairs = pairs[:m]
    payloads = []
    parse_fns = []  # 每条 payload 配一个 parse_fn(legacy=_parse_rubric; pq=_parse_grader 闭包)
    for r, fr in pairs:
        op = fr["extra_info"].get("options_prompt", "")
        cot = _clean_turn1_only(r["output"], op) if args.clean_turn1 \
            else _normalize_cot(_extract_turn1_cot(r["output"], op))
        criteria = _resolve_criteria(fr)
        payloads.append(_build_test_payload(fr["extra_info"]["frame_paths"], cot, criteria, args.temp))
        if criteria:
            from tools.reward.causal_mcq_reward import _parse_grader
            parse_fns.append(lambda txt, c=criteria: _parse_grader(txt, c))
        else:
            parse_fns.append(_parse_rubric)
    judge_urls = [u if u.startswith("http") else f"http://{u}" for u in
                  os.environ["CAUSAL_MCQ_JUDGE_URLS"].split(",")]
    mode = "perquestion" if args.rubric_file else "legacy4axis"
    print(f"[rlstorm] fire {len(payloads)} concurrent across {len(judge_urls)} endpoints, "
          f"per_attempt_timeout={args.per_timeout}s retry_interval={args.retry_interval}s "
          f"max_attempts={args.max_attempts} temp={args.temp} top_p=0.7 "
          f"clean_turn1={args.clean_turn1} mode={mode}", flush=True)

    async def run():
        out = [None] * len(payloads)
        connector = aiohttp.TCPConnector(limit=0, limit_per_host=0)
        async with aiohttp.ClientSession(connector=connector) as session:
            t0 = time.time()
            tasks = [asyncio.create_task(_storm_task(
                session, judge_urls[i % len(judge_urls)], p,
                args.per_timeout, args.retry_interval, args.max_attempts, i, out, parse_fns[i]))
                for i, p in enumerate(payloads)]

            async def printer():
                while True:
                    await asyncio.sleep(20)
                    done = sum(1 for x in out if x is not None)
                    ok = sum(1 for x in out if x and x.get("ok"))
                    print(f"  [rlstorm] t={time.time()-t0:.0f}s done={done}/{len(payloads)} "
                          f"ok={ok}", flush=True)
                    if done >= len(payloads):
                        break
            await asyncio.gather(*tasks, printer(), return_exceptions=True)
            wall = time.time() - t0
        return out, wall

    out, wall = asyncio.run(run())
    n = len(out)
    n_ok = sum(1 for x in out if x and x.get("ok"))
    ok_lats = sorted(x["lat"] for x in out if x and x.get("ok"))
    attempts_list = [x["attempts"] for x in out if x]
    from collections import Counter
    print(f"\n== rlstorm 结果 ==", flush=True)
    print(f"  wall: {wall:.1f}s ({wall/60:.1f}min)")
    print(f"  成功拿到 rubric: {n_ok}/{n} = {n_ok/n:.1%}")
    if ok_lats:
        print(f"  成功者总时延(开火→拿到分): p50={_pct(ok_lats,.5):.1f}s "
              f"p90={_pct(ok_lats,.9):.1f}s p99={_pct(ok_lats,.99):.1f}s max={max(ok_lats):.1f}s")
    print(f"  尝试次数分布: {dict(sorted(Counter(attempts_list).items()))}")
    fail_errs = Counter(x.get("err", "") for x in out if x and not x.get("ok"))
    if fail_errs:
        print(f"  失败原因({sum(fail_errs.values())} 个):")
        for e, c in fail_errs.most_common():
            print(f"    {c}x  {e[:80]}")
    print(f"\n  >> {n_ok}/{n} 在 {wall/60:.1f}min 内拿到分; 失败 {n-n_ok} 个"
          f"(多为 400/超时, 修 max_model_len 65536 + 降并发后可消除)", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--judge-urls", default=_DEFAULT_JUDGE_URLS,
                    help="逗号分隔 host:port 列表")
    ap.add_argument("--rubric-file", default=None,
                    help="perquestion rubrics jsonl(带 extra_info.rubric_criteria); 指定后 "
                         "simulate/quality/variance/rlstorm 切 perquestion grader, 否则走 legacy 4 轴")
    sub = ap.add_subparsers(dest="cmd", required=True)

    s = sub.add_parser("simulate")
    s.add_argument("--rollout-step", type=int, default=1)
    s.add_argument("--workers", type=int, default=32)
    s.add_argument("--limit", type=int, default=0, help="只取前 N 条(0=全步)")

    q = sub.add_parser("quality")
    q.add_argument("--n", type=int, default=80)
    q.add_argument("--steps", type=int, nargs="*", default=None)
    q.add_argument("--temp", type=float, default=1.0)
    q.add_argument("--workers", type=int, default=16)
    q.add_argument("--clean-turn1", action="store_true",
                   help="用激进 turn-1 隔离(剥 user/assistant/turn-2/FINAL_CHOICE)对比 reward 真实路径")

    v = sub.add_parser("variance")
    v.add_argument("--n", type=int, default=12)
    v.add_argument("--k", type=int, default=3)
    v.add_argument("--temp", type=float, default=1.0)
    v.add_argument("--clean-turn1", action="store_true")

    c = sub.add_parser("concurrency")
    c.add_argument("--m", type=int, default=512)
    c.add_argument("--temp", type=float, default=1.0)
    c.add_argument("--clean-turn1", action="store_true")

    rs = sub.add_parser("rlstorm", help="一次性发 N 并发, 每条 2s 重试直到全拿到 rubric")
    rs.add_argument("--m", type=int, default=0, help="并发数(0=取整步 rollout, ~1024)")
    rs.add_argument("--rollout-step", type=int, default=1)
    rs.add_argument("--per-timeout", type=float, default=30.0)
    rs.add_argument("--retry-interval", type=float, default=2.0)
    rs.add_argument("--max-attempts", type=int, default=8)
    rs.add_argument("--temp", type=float, default=1.0)
    rs.add_argument("--clean-turn1", action="store_true")

    args = ap.parse_args()
    _setup_judge_env(args.judge_urls, getattr(args, "rubric_file", None))
    print(f"judge_urls = {os.environ['CAUSAL_MCQ_JUDGE_URLS']}")
    print(f"rubric_file = {getattr(args, 'rubric_file', None)} "
          f"-> mode = {os.environ.get('CAUSAL_MCQ_RUBRIC_MODE', 'legacy4axis')}\n")
    if args.cmd == "simulate":
        cmd_simulate(args)
    elif args.cmd == "quality":
        cmd_quality(args)
    elif args.cmd == "variance":
        cmd_variance(args)
    elif args.cmd == "concurrency":
        cmd_concurrency(args)
    elif args.cmd == "rlstorm":
        cmd_rlstorm(args)


if __name__ == "__main__":
    main()
