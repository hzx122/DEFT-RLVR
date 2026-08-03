#!/usr/bin/env python3
"""对比不同 rubric judge prompt 的打分稳定性(同输入 K 次方差)。

目的: 在 temp=1.0/top_p=0.7(RL 实际采样配置)下, 找到使「同一 CoT 多次打分一致」的 prompt。
不降温度, 纯靠 prompt 优化解决方差(用户决策)。

复用 tools/reward/causal_mcq_reward.py 的 _parse_rubric/_rubric_weights/RUBRIC_AXES 和
test_rubric_judge_offline.py 的数据加载/clean-turn1 逻辑(代码复用优先)。

机制: 取 n 条真实 rollout CoT + 配对帧, 对每个 prompt 变体各打 k 次, 算 rubric 的
span(max-min)/完全稳定率/四轴 flip 率, 打印对比表。

用法:
  python3 tools/reward/test_rubric_prompt_variance.py \
    --judge-urls "http://JUDGE_HOST:8920,..." --n 10 --k 4 --temp 1.0 --top-p 0.7
"""
from __future__ import annotations

import argparse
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

# 复用现有数据加载/clean-turn1(不重写)
from tools.reward.test_rubric_judge_offline import (  # noqa: E402
    _DEFAULT_JUDGE_URLS, _load_frames_index, _load_rollout, _matched_records,
    _clean_turn1_only,
)
from tools.reward.causal_mcq_reward import (  # noqa: E402
    _parse_rubric, _rubric_weights, RUBRIC_AXES, RUBRIC_SYSTEM, RUBRIC_PROMPT,
)


def _build_messages(system: str, user_prompt: str, frame_paths, cot: str) -> list[dict]:
    """与 reward _build_judge_messages 同构, 但 system/prompt 可注入(用于对比变体)。"""
    user_content: list[dict[str, Any]] = [{"type": "text", "text": user_prompt}]
    for cam_idx, cam_paths in enumerate(frame_paths or []):
        if not cam_paths:
            continue
        user_content.append({"type": "text", "text": f"Camera stream {cam_idx + 1}, oldest to newest."})
        for p in cam_paths:
            url = p if p.startswith("file://") else f"file://{p}"
            user_content.append({"type": "image_url", "image_url": {"url": url}})
    user_content.append({"type": "text", "text": f"<candidate chain-of-thought>\n{cot}"})
    return [{"role": "system", "content": system}, {"role": "user", "content": user_content}]


# ---------- prompt 变体 ----------
# baseline = 当前线上 reward 的 prompt(RUBRIC_SYSTEM/RUBRIC_PROMPT)。
# v1 = 操作化各轴判据 + 不确定→NO 默认 + 收紧输出格式(无额外 token)。
V1_SYSTEM = (
    "You are a strict perception verifier for autonomous-driving reasoning. You see the scene "
    "(multi-view frames + ego state) and ONE candidate chain-of-thought. You are NOT told the "
    "correct maneuver and must NOT assume any maneuver is correct. Your job is to verify, against "
    "ONLY what is visible in the frames, whether each factual claim in the reasoning is true, "
    "specific, and self-consistent. Verify claims one by one: if a cited object/agent/road-feature "
    "is clearly visible, it is grounded; if it is not visible or only vaguely implied, it is "
    "ungrounded. A fluent but ungrounded claim (e.g. inventing a stopped car, a pedestrian, a "
    "traffic island, a red light, or claiming the road is 'clear' when something is present) must "
    "be marked NO. When you are uncertain whether a claim is supported by the frames, default to "
    "NO on the relevant axis. Do not let fluency or a plausible-sounding plan override what the "
    "frames actually show."
)

V1_PROMPT = (
    "Verify the chain-of-thought against the frames. For each axis answer YES or NO by these rules:\n"
    "- GROUNDING: YES only if every concrete object/agent/road-feature the reasoning cites is clearly "
    "visible in the frames. NO if any cited cue is not visible, mislabeled, or only vaguely implied.\n"
    "- NO_HALLUCINATION: YES only if no claim contradicts the frames and nothing is invented. NO if any "
    "claim asserts something the frames do not support.\n"
    "- SPECIFICITY: YES only if the reasoning refers to concrete, scene-specific cues (specific vehicles, "
    "lanes, signs). NO if it is generic boilerplate that would fit any driving scene.\n"
    "- COHERENCE: YES only if the evidence-to-consequence logic is internally consistent with no "
    "self-contradiction. NO if it contradicts itself.\n"
    "If you are uncertain about an axis, answer NO for that axis.\n"
    "Output EXACTLY four lines, nothing else — no reasoning, no preamble:\n"
    "GROUNDING: <YES|NO>\nNO_HALLUCINATION: <YES|NO>\n"
    "SPECIFICITY: <YES|NO>\nCOHERENCE: <YES|NO>"
)

# v2 = v1 + 要求先输出一行证据摘要再给四行判定(用 CoT 锚定降低直接采样的方差)。
V2_SYSTEM = V1_SYSTEM  # 同 v1

V2_PROMPT = (
    "Verify the chain-of-thought against the frames. First, on one line, list the concrete objects/"
    "agents/road-features the reasoning cites that you can confirm in the frames (or 'none' if it "
    "cites nothing visible). Then answer four axes YES or NO by these rules:\n"
    "- GROUNDING: YES only if every cited cue is clearly visible. NO if any cited cue is not visible, "
    "mislabeled, or only vaguely implied.\n"
    "- NO_HALLUCINATION: YES only if no claim contradicts the frames and nothing is invented. NO otherwise.\n"
    "- SPECIFICITY: YES only if the reasoning is scene-specific. NO if generic boilerplate.\n"
    "- COHERENCE: YES only if internally consistent. NO if it contradicts itself.\n"
    "If uncertain about an axis, answer NO for that axis.\n"
    "Output EXACTLY five lines, nothing else — line 1 is 'EVIDENCE: <...>' then the four verdict lines:\n"
    "EVIDENCE: <one short line of confirmed cues, or none>\n"
    "GROUNDING: <YES|NO>\nNO_HALLUCINATION: <YES|NO>\n"
    "SPECIFICITY: <YES|NO>\nCOHERENCE: <YES|NO>"
)

# v3 = v1 基础上把 SPECIFICITY/COHERENCE 也做成「可核查亮线判据」(像 GROUNDING 那样
# 稳定), 并强化「不确定→NO」+ 禁止任何解释性输出。
V3_SYSTEM = (
    "You are a strict perception verifier for autonomous-driving reasoning. You see the scene "
    "(multi-view frames + ego state) and ONE candidate chain-of-thought. You are NOT told the "
    "correct maneuver and must NOT assume any maneuver is correct. Verify each factual claim "
    "against ONLY what is visible in the frames. A claim is grounded only if the object/agent/"
    "road-feature it names is clearly visible; a fluent but ungrounded claim (inventing a stopped "
    "car, pedestrian, traffic island, red light, or calling the road 'clear' when something is "
    "present) is a hallucination. Decide each axis by a single objective test, not by how plausible "
    "the plan sounds. When the test is borderline or you cannot verify it from the frames, answer "
    "NO. Never let fluency override what the frames show."
)

V3_PROMPT = (
    "Score four axes YES or NO. Each uses one objective test:\n"
    "- GROUNDING: walk through every concrete object/agent/road-feature the reasoning cites. "
    "YES only if ALL of them are clearly visible in the frames. NO if even one cited cue is not "
    "visible, mislabeled, or only vaguely implied.\n"
    "- NO_HALLUCINATION: YES only if no claim contradicts the frames and nothing is invented. "
    "NO if any single claim asserts something the frames do not support.\n"
    "- SPECIFICITY: YES only if the reasoning ties its plan to at least one concrete visible cue "
    "named by type or position (e.g. 'the white van in the left lane', 'the stop line ahead'). "
    "NO if it uses only generic phrases ('the car ahead', 'proceed safely', 'check surroundings') "
    "that would fit any scene.\n"
    "- COHERENCE: scan for any pair of statements that assert incompatible facts (e.g. 'the road "
    "is clear' AND 'a car blocks the lane'). YES only if no such contradicting pair exists. "
    "NO if you can find even one contradiction.\n"
    "Borderline or unvervable axis -> NO.\n"
    "Output EXACTLY four lines, no reasoning, no preamble, no extra text:\n"
    "GROUNDING: <YES|NO>\nNO_HALLUCINATION: <YES|NO>\n"
    "SPECIFICITY: <YES|NO>\nCOHERENCE: <YES|NO>"
)

# v4 = 强制每轴先吐一个「感知事实标签」再机械推导 verdict, 把采样从主观质量判断挪到
# 客观感知事实上(visible=all|some|none 比 "specific? yes/no" 更锚定)。输出仍可被 _parse_rubric
# 抓到(末尾 YES|NO)。
V4_SYSTEM = (
    "You are a strict perception verifier for autonomous-driving reasoning. You see the scene "
    "(multi-view frames + ego state) and ONE candidate chain-of-thought. You are NOT told the "
    "correct maneuver and must NOT assume any maneuver is correct. For each axis you will first "
    "state a short objective fact about the frames, then derive the verdict mechanically from "
    "that fact. State only what is clearly visible; if a cue is not clearly visible, treat it as "
    "absent. Never let fluency override what the frames show."
)

V4_PROMPT = (
    "For each axis output ONE line in EXACTLY this form: '<AXIS>: <fact-tag> -> <YES|NO>'. "
    "No other text. Use these fact-tags and rules:\n"
    "- GROUNDING: fact-tag = 'cited-visible=all' if every cited object/agent/road-feature is clearly "
    "visible, else 'cited-visible=some/none'. Rule: all -> YES; some/none -> NO.\n"
    "- NO_HALLUCINATION: fact-tag = 'unsupported-claims=none' if no claim contradicts/is invented by "
    "the frames, else 'unsupported-claims=any'. Rule: none -> YES; any -> NO.\n"
    "- SPECIFICITY: fact-tag = 'concrete-cue-named=yes' if the reasoning names at least one concrete "
    "visible cue by type/position, else 'no'. Rule: yes -> YES; no -> NO.\n"
    "- COHERENCE: fact-tag = 'self-contradictions=none' if no two statements assert incompatible "
    "facts, else 'any'. Rule: none -> YES; any -> NO.\n"
    "Output EXACTLY these four lines, nothing else:\n"
    "GROUNDING: <tag> -> <YES|NO>\nNO_HALLUCINATION: <tag> -> <YES|NO>\n"
    "SPECIFICITY: <tag> -> <YES|NO>\nCOHERENCE: <tag> -> <YES|NO>"
)

def _parse_rubric_v4(text: str) -> dict[str, int] | None:
    """v4 fact-tag 格式: 'AXIS: <tag> -> <YES|NO>'. 抓 -> 后的 YES/NO。
    生产 _parse_rubric 要求 YES/NO 紧跟冒号, v4 不满足, 故本地解析。"""
    out: dict[str, int] = {}
    for ax in RUBRIC_AXES:
        m = re.search(rf"{ax}\s*:.*?->\s*(YES|NO)", text or "", flags=re.IGNORECASE)
        if not m:
            return None
        out[ax] = 1 if m.group(1).upper() == "YES" else 0
    return out

VARIANTS = {
    "baseline": (RUBRIC_SYSTEM, RUBRIC_PROMPT),
    "v1_opdef": (V1_SYSTEM, V1_PROMPT),
    "v2_evidence": (V2_SYSTEM, V2_PROMPT),
    "v3_brightline": (V3_SYSTEM, V3_PROMPT),
    "v4_facttag": (V4_SYSTEM, V4_PROMPT),
}

# v4 用本地解析器(格式不同), 其余用生产 _parse_rubric。
PARSERS = {
    "v4_facttag": _parse_rubric_v4,
}


def _post(judge_urls: list[str], payload: dict, timeout: float = 30) -> tuple[str | None, str]:
    import requests
    err = ""
    for url in judge_urls[:]:
        try:
            r = requests.post(f"{url.rstrip('/')}/v1/chat/completions", json=payload, timeout=timeout)
            if r.status_code == 200:
                txt = (r.json().get("choices") or [{}])[0].get("message", {}).get("content", "")
                return txt, ""
            err = f"http {r.status_code}: {r.text[:120]}"
        except Exception as e:
            err = f"{type(e).__name__}: {e}"
    return None, err


def _payload(messages, temp, top_p, max_tokens):
    return {
        "model": os.environ.get("CAUSAL_MCQ_JUDGE_MODEL", "default"),
        "messages": messages,
        "temperature": temp, "top_p": top_p, "max_tokens": max_tokens,
        "stream": False, "chat_template_kwargs": {"enable_thinking": False},
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--judge-urls", default=_DEFAULT_JUDGE_URLS)
    ap.add_argument("--n", type=int, default=10)
    ap.add_argument("--k", type=int, default=4)
    ap.add_argument("--temp", type=float, default=1.0)
    ap.add_argument("--top-p", type=float, default=0.7)
    ap.add_argument("--max-tokens", type=int, default=128)
    ap.add_argument("--workers", type=int, default=16)
    ap.add_argument("--rollout-step", type=int, default=1)
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--variants", nargs="*", default=list(VARIANTS.keys()))
    args = ap.parse_args()

    os.environ["CAUSAL_MCQ_JUDGE_URLS"] = args.judge_urls
    os.environ.setdefault("CAUSAL_MCQ_JUDGE_MODEL", "default")
    judge_urls = [u if u.startswith("http") else f"http://{u}" for u in args.judge_urls.split(",")]
    weights = _rubric_weights()

    frames_idx = _load_frames_index()
    pairs = _matched_records(_load_rollout(args.rollout_step), frames_idx)
    random.seed(args.seed)
    random.shuffle(pairs)
    pairs = pairs[: args.n]
    print(f"[prompt-variance] {len(pairs)} inputs × {args.k} repeats × {len(args.variants)} variants, "
          f"temp={args.temp} top_p={args.top_p} max_tokens={args.max_tokens}")
    print(f"  variants: {args.variants}\n")

    # 预清洗 CoT
    cleaned = []
    for r, fr in pairs:
        op = fr["extra_info"].get("options_prompt", "")
        cot = _clean_turn1_only(r["output"], op)
        cleaned.append((fr["extra_info"]["frame_paths"], cot))

    # 构建所有 (variant, input, repeat) 任务
    tasks = []  # (vname, i, repeat, payload)
    for vname in args.variants:
        system, user = VARIANTS[vname]
        for i, (fps, cot) in enumerate(cleaned):
            msgs = _build_messages(system, user, fps, cot)
            for rep in range(args.k):
                tasks.append((vname, i, rep, _payload(msgs, args.temp, args.top_p, args.max_tokens)))

    print(f"  firing {len(tasks)} calls across {args.workers} workers...")
    t0 = time.time()
    results: dict[tuple[str, int], list] = {}
    with ThreadPoolExecutor(max_workers=args.workers) as ex:
        futs = {ex.submit(_post, judge_urls, t[3]): t for t in tasks}
        for n_done, fut in enumerate(as_completed(futs), 1):
            vname, i, rep, _ = futs[fut]
            txt, err = fut.result()
            parser = PARSERS.get(vname, _parse_rubric)
            parsed = parser(txt) if txt else None
            rub = sum(w * parsed[ax] for w, ax in zip(weights, RUBRIC_AXES)) if parsed else None
            results.setdefault((vname, i), []).append((rep, parsed, rub, txt, err))
            if n_done % 50 == 0:
                print(f"  ...{n_done}/{len(tasks)} ({time.time()-t0:.1f}s)")
    print(f"  done in {time.time()-t0:.1f}s\n")

    # 汇总
    for vname in args.variants:
        print(f"======== {vname} ========")
        spans = []
        n_stable = 0
        n_valid = 0
        axis_flips = {ax: 0 for ax in RUBRIC_AXES}
        axis_groups = {ax: 0 for ax in RUBRIC_AXES}
        n_parse_fail = 0
        for i in range(len(cleaned)):
            recs = sorted(results.get((vname, i), []))
            rubs = [r[2] for r in recs if r[2] is not None]
            n_parse_fail += sum(1 for r in recs if r[2] is None)
            if len(rubs) >= 2:
                n_valid += 1
                sp = max(rubs) - min(rubs)
                spans.append(sp)
                if sp == 0:
                    n_stable += 1
                # 四轴 flip 率(同一输入某轴在 k 次里既出现 YES 又出现 NO)
                for ax in RUBRIC_AXES:
                    vals = [r[1][ax] for r in recs if r[1] is not None]
                    if len(vals) >= 2:
                        axis_groups[ax] += 1
                        if len(set(vals)) > 1:
                            axis_flips[ax] += 1
        if spans:
            print(f"  完全稳定(span=0): {n_stable}/{n_valid} = {n_stable/n_valid:.2%}")
            print(f"  rubric span: mean={statistics.mean(spans):.3f} max={max(spans):.3f}")
            print(f"  parse_fail 次数: {n_parse_fail} / {len(cleaned)*args.k}")
            print(f"  四轴 flip 率(同输入 k 次内既YES又NO 的输入占比):")
            for ax in RUBRIC_AXES:
                g = axis_groups[ax]
                print(f"    {ax:18s}: {axis_flips[ax]}/{g} = "
                      f"{(axis_flips[ax]/g if g else 0):.2%}")
        else:
            print(f"  无有效样本(parse_fail 全失败?) parse_fail={n_parse_fail}")
        # 逐输入序列
        print("  逐输入 rubric 序列:")
        for i in range(len(cleaned)):
            recs = sorted(results.get((vname, i), []))
            seq = [round(r[2], 2) if r[2] is not None else None for r in recs]
            print(f"    [{i}] {seq}")
        print()


if __name__ == "__main__":
    main()
