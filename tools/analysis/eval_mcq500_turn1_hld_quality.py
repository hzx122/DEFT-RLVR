#!/usr/bin/env python3
"""mcq500 平行评测分支: 把 turn-1 dump 当「开放式高层轨迹决策预测」, 出两个指标。

两个 ckpt: RL 前 base_model vs RL 后 base_S1050(代理 S1020, 已落盘 dump)。
纯 post-hoc: turn-1 CoT 在 dump 的 output 字段(output[:find("PART 2")]), 帧路径在
val jsonl 的 extra_info.frame_paths(3 相机×3 帧=9 jpg), oracle action_label 在源文件。
唯一新计算 = rubric judge 调用(4节点 Qwen3.6-35B-A3B 服务)。

指标 1 (CoT 质量, GT-盲): legacy4axis rubric judge 对 turn-1 CoT+9帧 打四轴
  GROUNDING/NO_HALLUCINATION/SPECIFICITY/COHERENCE, 加权 0.3/0.3/0.1/0.3 ∈[0,1]。
  复用 causal_mcq_reward 的 RUBRIC_SYSTEM/RUBRIC_PROMPT/_parse_rubric/_build_judge_messages
  + judge_client.chat_with_retry。judge 不见 oracle/gt。
指标 2 (预测准确度, HLD↔gt 一致性):
  - 主轨(GT-aware judge): judge 读 HLD + oracle action_label + gt waypoints, 出
    DIRECTION_MATCH/SPEED_MATCH 两轴 YES/NO(新 prompt), full=dir&speed。text-only 快。
  - 辅轨(离线桶匹配): 关键词桶 direction-only / speed+direction vs oracle action_label,
    附 stop 桶坍缩说明(已知 "decelerate to a stop" 含 stop 归 stop)。
参考列: 同 ckpt turn-2(rewarded) mcq_correct 作 ceiling(已在 dump)。

judge URL 走 env CAUSAL_MCQ_JUDGE_URLS(同 reward), 复用 judge_client.parse_judge_urls。
默认 n=8(同主实验 headline 口径); --max-samples / --max-questions 可 smoke。
直接跑: cd tools/analysis && CAUSAL_MCQ_JUDGE_URLS=<urls> python3 eval_mcq500_turn1_hld_quality.py
"""
from __future__ import annotations

import argparse
import json
import os
import re
import sys
import time
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "tools" / "reward"))  # 复用 reward 模块(judge_client/causal_mcq_reward 在 tools/reward/)

# ---- 路径(默认相对 REPO 同级 DEFT-RLVR-data/data; 可 CLI --src/--val/--dump-dir 覆盖) ----
_DATA = REPO / ".." / "DEFT-RLVR-data" / "data"
SRC = Path(os.environ.get("MCQ500_SRC", str(_DATA / "causal_mcq_500.jsonl")))
VAL = Path(os.environ.get("MCQ500_VAL", str(_DATA / "causal_mcq_500_val.jsonl")))
DUMP_DIR = Path(os.environ.get("MCQ500_DUMP_DIR", str(REPO / "verl_run" / "log" / "CausalMCQ-RL-Qwen3VL-8B")))
CKPTS = ["base_model", "base_S1050"]  # 默认基线(RL前 vs BASE run S1050); 扩展用 --ckpts 覆盖, 不改源码
OUT_ROOT = Path(os.environ.get("MCQ500_OUT_ROOT", str(REPO / "outputs" / "mcq500_open_eval_default")))  # scratch 默认; 真正跑用 --out-root 换目录, 别覆盖 precious 结果

PART2 = "PART 2"
HLD_RE = re.compile(r"HIGH_LEVEL_DECISION\s*:.*", re.IGNORECASE)
CHOICE_RE = re.compile(r"FINAL_CHOICE\s*:\s*([A-Ha-h])")

# ---- 复用 reward 的 4 轴 rubric ----
import importlib.util


def _load_reward_mod():
    """从文件路径 import causal_mcq_reward(避免 sys.path 污染 + 触发 reward 副作用)。"""
    spec = importlib.util.spec_from_file_location(
        "causal_mcq_reward", REPO / "tools/reward/causal_mcq_reward.py")
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)  # noqa
    return m


REW = _load_reward_mod()
# 新 import judge_client(同目录)
sys.path.insert(0, str(REPO / "tools/reward"))
from judge_client import chat_with_retry, parse_judge_urls  # noqa: E402

JUDGE_MODEL = os.environ.get("CAUSAL_MCQ_JUDGE_MODEL", "default")
JUDGE_TIMEOUT = float(os.environ.get("CAUSAL_MCQ_JUDGE_TIMEOUT", "120"))
JUDGE_MAX_TOKENS = int(os.environ.get("CAUSAL_MCQ_JUDGE_MAX_TOKENS", "128"))
JUDGE_RETRY = float(os.environ.get("CAUSAL_MCQ_JUDGE_RETRY_INTERVAL", "2"))
JUDGE_MAX_ATTEMPTS = int(os.environ.get("CAUSAL_MCQ_JUDGE_MAX_ATTEMPTS", "50"))

# ============== GT-aware 一致性 judge prompt(新, text-only) ==============
# judge 读 HLD(预测) + oracle action_label + gt waypoints, 出 DIRECTION_MATCH/SPEED_MATCH
# 两轴 YES/NO(fact-tag -> verdict, 同 4 轴稳定化套路)。GT-aware(预测准确度必然要看 gt)。
CONS_SYSTEM = (
    "You are a strict trajectory-matching verifier for autonomous-driving decisions. "
    "You are given ONE predicted high-level decision (free text: direction + speed regime + cause) "
    "and the GROUND-TRUTH future maneuver (a semantic action label + the gt waypoint xy sequence). "
    "Your job is to decide whether the PREDICTED decision matches the GROUND-TRUTH maneuver along two "
    "independent axes: DIRECTION and SPEED. For each axis first state a short objective fact, then "
    "derive the verdict mechanically. Judge the predicted decision ONLY against the ground truth, "
    "not against what would be a safe/legal drive."
)
CONS_PROMPT = (
    "For each axis output ONE line in EXACTLY this form: '<AXIS>: <fact-tag> -> <YES|NO>'. "
    "No other text. Use these fact-tags and rules:\n"
    "- DIRECTION: fact-tag = 'pred-dir=<L|R|S|LC>' derived from the predicted decision's lateral intent "
    "(left=L, right=R, straight/forward=S, lane-change=LC, unsure=U); compare to the gt maneuver's "
    "lateral intent (from the label + the sign of gt waypoints' y). Rule: same lateral intent -> YES; "
    "different (e.g. pred straight vs gt left) -> NO; either unsure -> NO.\n"
    "- SPEED: fact-tag = 'pred-spd=<stop|decel|constant|accel>' derived from the predicted speed regime; "
    "compare to the gt maneuver's speed regime (from the label; use gt waypoints as confirmation: a gt "
    "trajectory that keeps moving far = constant/accel, one that halts = stop, one that shortens = decel). "
    "Rule: same regime -> YES; different (e.g. pred stop vs gt acceleration) -> NO; unsure -> NO.\n"
    "Output EXACTLY these two lines, nothing else:\n"
    "DIRECTION_MATCH: <tag> -> <YES|NO>\nSPEED_MATCH: <tag> -> <YES|NO>"
)


def _parse_consistency(text: str) -> dict[str, int] | None:
    out: dict[str, int] = {}
    for ax in ("DIRECTION_MATCH", "SPEED_MATCH"):
        m = re.search(rf"{ax}\s*:.*?->\s*(YES|NO)", text or "", flags=re.IGNORECASE)
        if not m:
            m = re.search(rf"{ax}\s*:\s*(YES|NO)", text or "", flags=re.IGNORECASE)
        if not m:
            return None
        out[ax] = 1 if m.group(1).upper() == "YES" else 0
    return out


def _build_consistency_messages(hld: str, oracle_label: str, gt_wp: list) -> list[dict]:
    gt = gt_wp or []
    if gt:
        xs = [p[0] for p in gt if isinstance(p[0], (int, float))]
        ys = [p[1] for p in gt if isinstance(p[1], (int, float))]
        net_x = (xs[-1] - xs[0]) if len(xs) >= 2 else 0
        net_y = (ys[-1] - ys[0]) if len(ys) >= 2 else 0
        gt_summary = f"net_disp=({net_x:.2f},{net_y:.2f}) n_pts={len(gt)} mean_y={sum(ys)/len(ys):.2f}"
        gt_xy = ", ".join(f"({p[0]:.2f},{p[1]:.2f})" for p in gt[:10])
    else:
        gt_summary, gt_xy = "(none)", ""
    user = (
        f"GROUND-TRUTH maneuver label: {oracle_label}\n"
        f"GROUND-TRUTH waypoints xy: [{gt_xy}]\n"
        f"gt summary: {gt_summary}\n\n"
        f"PREDICTED high-level decision:\n{hld}\n\n"
        f"{CONS_PROMPT}"
    )
    return [{"role": "system", "content": CONS_SYSTEM}, {"role": "user", "content": user}]


# ============== 离线桶匹配(辅轨, 零 judge) ==============
SPEED_KW = [
    ("stop", ["stop", "to a zero", "to zero", "come to a stop"]),
    ("decel", ["decel", "slow", "brake"]),
    ("accel", ["accel", "speed up", "increase speed"]),
    ("constant", ["constant speed", "hold speed", "hold ~", "maintain speed", "keep speed", "steady"]),
]
DIR_KW = [
    ("lane-change", ["lane change", "lane to", "change lane"]),
    ("left", ["left", "leftward"]),
    ("right", ["right", "rightward"]),
    ("straight", ["straight", "forward", "go ahead"]),
]


def speed_bucket(t: str) -> str:
    t = (t or "").lower()
    for n, kws in SPEED_KW:
        if any(k in t for k in kws):
            return n
    return "?"


def dir_bucket(t: str) -> str:
    t = (t or "").lower()
    hits = [n for n, kws in DIR_KW if any(k in t for k in kws)]
    if not hits:
        return "?"
    if len(hits) > 1:
        return "ambiguous"
    return hits[0]


# ============== 数据装载 ==============
def load_source() -> dict:
    m = {}
    for line in open(SRC):
        r = json.loads(line)
        cm = r.get("causal_meta") or {}
        mcq = r.get("mcq") or {}
        cands = mcq.get("candidates") or []
        oi = mcq.get("oracle_option_index")
        ol = cands[oi].get("action_label") if oi is not None and oi < len(cands) else None
        wp = cands[oi].get("waypoints_xy") if oi is not None and oi < len(cands) else (r.get("future_trajectory") or [])
        m[r["token"]] = {"oracle_label": ol, "cls": cm.get("cls"), "source": cm.get("source"),
                         "net_turn": cm.get("net_turn"), "gt_wp": wp,
                         "oracle_letter": mcq.get("oracle_option_letter")}
    return m


def load_val() -> dict:
    m = {}
    for line in open(VAL):
        r = json.loads(line)
        ei = r.get("extra_info") or {}
        m[ei.get("token")] = {"frame_paths": ei.get("frame_paths") or [],
                              "oracle_letter": ei.get("oracle_letter")}
    return m


def extract_turn1(output: str) -> tuple[str, str]:
    idx = output.find(PART2)
    t1 = output[:idx] if idx >= 0 else output
    t1 = re.sub(r"\n\s*user\s*$", "", t1.strip()).strip()
    m = HLD_RE.findall(t1)
    hld = m[-1].strip() if m else ""
    return t1, hld


def load_dump(ckpt: str) -> dict:
    """token -> list[{turn1,hld,mcq_correct,parsed_letter}] (按 dump 行序, 前 n 个)。"""
    f = DUMP_DIR / f"MCQ500Val_{ckpt}/validation/0.jsonl"
    by: dict[str, list[dict]] = defaultdict(list)
    for line in open(f):
        r = json.loads(line)
        tok = (r.get("gts") or {}).get("token")
        out = r.get("output", "")
        t1, hld = extract_turn1(out)
        ch = CHOICE_RE.findall(out)
        by[tok].append({"turn1": t1, "hld": hld, "mcq_correct": r.get("mcq_correct"),
                        "parsed_letter": (ch[-1].upper() if ch else None)})
    return by


# ============== judge 调用(并发) ==============
def judge_4axis(urls, frame_paths, cot) -> tuple[float | None, dict | None]:
    """指标1: legacy4axis rubric, 复用 _build_judge_messages + _parse_rubric + weights。"""
    msgs = REW._build_judge_messages(frame_paths, cot)
    payload = {"model": JUDGE_MODEL, "messages": msgs, "temperature": 1.0, "top_p": 0.7,
               "max_tokens": JUDGE_MAX_TOKENS, "stream": False,
               "chat_template_kwargs": {"enable_thinking": False}}
    parsed, _ = chat_with_retry(urls, payload, timeout=JUDGE_TIMEOUT,
                                retry_interval=JUDGE_RETRY, max_attempts=JUDGE_MAX_ATTEMPTS,
                                parse_fn=REW._parse_rubric, tag="rubric4axis")
    if parsed is None:
        return None, None
    ws = REW._rubric_weights()
    score = sum(parsed.get(a, 0) * w for a, w in zip(REW.RUBRIC_AXES, ws))
    return score, parsed


def judge_consistency(urls, hld, oracle_label, gt_wp) -> dict | None:
    """指标2主轨: GT-aware DIRECTION_MATCH/SPEED_MATCH。text-only。"""
    if not hld:
        return None
    msgs = _build_consistency_messages(hld, oracle_label, gt_wp)
    payload = {"model": JUDGE_MODEL, "messages": msgs, "temperature": 1.0, "top_p": 0.7,
               "max_tokens": 96, "stream": False,
               "chat_template_kwargs": {"enable_thinking": False}}
    parsed, _ = chat_with_retry(urls, payload, timeout=60, retry_interval=2,
                                max_attempts=20, parse_fn=_parse_consistency, tag="consistency")
    return parsed


def bucket_match(hld, oracle_label) -> dict:
    """指标2辅轨: 离线桶匹配(已知 stop 桶坍缩)。"""
    hs, hd = speed_bucket(hld), dir_bucket(hld)
    os_, od = speed_bucket(oracle_label), dir_bucket(oracle_label)
    dir_ok = (hd == od and od not in ("?", "ambiguous")) or hd == "ambiguous"
    spd_ok = (hs == os_ and os_ != "?")
    return {"hld_speed": hs, "hld_dir": hd, "oracle_speed": os_, "oracle_dir": od,
            "dir_ok": bool(dir_ok), "speed_ok": bool(spd_ok),
            "full_ok": bool(dir_ok and spd_ok)}


# ============== 主流程 ==============
def main():
    global CKPTS, OUT_ROOT, SRC, VAL, DUMP_DIR  # CLI 覆盖, 让后续 agent 不改源码即可扩展
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpts", default=None,
                    help=f"逗号分隔的 ckpt 名(对应 dump 目录 MCQ500Val_<name>), "
                         f"覆盖默认 {CKPTS}; 例 base_model,v13_S1050,v13_S600")
    ap.add_argument("--out-root", default=None,
                    help=f"产物目录, 覆盖默认 {OUT_ROOT}; 不同 ckpt 组合务必换目录避免覆盖")
    ap.add_argument("--src", default=None, help=f"源 mcq jsonl(含候选 action_label/waypoints), 覆盖默认 {SRC}")
    ap.add_argument("--val", default=None, help=f"val jsonl(含 frame_paths), 覆盖默认 {VAL}")
    ap.add_argument("--dump-dir", default=None, help=f"val-only dump 根(下含 MCQ500Val_<ckpt>/validation/0.jsonl), 覆盖默认 {DUMP_DIR}")
    ap.add_argument("--max-samples", type=int, default=8, help="每题取前 N 个采样(默认8)")
    ap.add_argument("--max-questions", type=int, default=500)
    ap.add_argument("--workers", type=int, default=32)
    ap.add_argument("--skip-rubric", action="store_true", help="跳过指标1(只跑指标2)")
    ap.add_argument("--skip-consistency", action="store_true", help="跳过指标2主轨")
    ap.add_argument("--smoke", action="store_true", help=argparse.SUPPRESS)
    args = ap.parse_args()
    if args.smoke:
        args.max_questions = 5
        args.max_samples = 1
    if args.ckpts:
        CKPTS = [c.strip() for c in args.ckpts.split(",") if c.strip()]
    if args.out_root:
        OUT_ROOT = Path(args.out_root)
    if args.src:
        SRC = Path(args.src)
    if args.val:
        VAL = Path(args.val)
    if args.dump_dir:
        DUMP_DIR = Path(args.dump_dir)
    # 预检: 所有 ckpt 的 dump 文件必须存在, 缺一个早退避免跑一半才挂
    missing = [c for c in CKPTS if not (DUMP_DIR / f"MCQ500Val_{c}/validation/0.jsonl").exists()]
    if missing:
        sys.exit(f"[FATAL] dump 缺失, 先确认这些 ckpt 跑过 mcq500 val-only 并落盘: {missing}\n"
                 f"  期望路径: {DUMP_DIR}/MCQ500Val_<ckpt>/validation/0.jsonl")
    urls = parse_judge_urls()
    print(f"judge urls: {urls or '(空→指标1/2主轨将全失败, 仅辅轨可用)'}")
    OUT_ROOT.mkdir(parents=True, exist_ok=True)

    src = load_source()
    val = load_val()
    dumps = {c: load_dump(c) for c in CKPTS}
    tokens = [t for t in src if t in val][:args.max_questions]
    print(f"questions={len(tokens)} ckpts={CKPTS} max_samples={args.max_samples} workers={args.workers}")

    # 构造任务列表: (ckpt, token, sidx)
    tasks = []
    for ck in CKPTS:
        for tok in tokens:
            for sidx in range(min(args.max_samples, len(dumps[ck].get(tok, [])))):
                tasks.append((ck, tok, sidx))
    print(f"total judge-call units: {len(tasks)} (每 unit: 指标1 + 指标2主轨)")

    rows = []
    done = [0]
    t0 = time.time()

    def _do(task):
        ck, tok, sidx = task
        s = dumps[ck].get(tok, [])[sidx]
        v = val.get(tok, {})
        sr = src.get(tok, {})
        fp = v.get("frame_paths") or []
        ol = sr.get("oracle_label")
        wp = sr.get("gt_wp") or []
        rec: dict[str, Any] = {"ckpt": ck, "token": tok, "sidx": sidx,
                              "cls": sr.get("cls"), "source": sr.get("source"),
                              "oracle_label": ol, "hld": s["hld"],
                              "mcq_correct": s["mcq_correct"]}
        # 指标1
        if (not args.skip_rubric) and urls and s["turn1"]:
            score, axes = judge_4axis(urls, fp, s["turn1"])
            rec["rubric_score"] = score
            if axes:
                rec.update({a: axes.get(a) for a in REW.RUBRIC_AXES})
        # 指标2主轨
        if (not args.skip_consistency) and urls:
            cons = judge_consistency(urls, s["hld"], ol, wp)
            if cons:
                rec["cons_dir"] = cons.get("DIRECTION_MATCH")
                rec["cons_speed"] = cons.get("SPEED_MATCH")
                rec["cons_full"] = int(cons.get("DIRECTION_MATCH") and cons.get("SPEED_MATCH"))
        # 指标2辅轨(离线)
        rec.update(bucket_match(s["hld"], ol))
        return rec

    with ThreadPoolExecutor(max_workers=args.workers) as ex:
        futs = {ex.submit(_do, t): t for t in tasks}
        for f in as_completed(futs):
            try:
                rows.append(f.result())
            except Exception as e:
                print(f"task err {futs[f]}: {e}", flush=True)
            done[0] += 1
            if done[0] % 200 == 0 or done[0] == len(tasks):
                el = time.time() - t0
                print(f"  done {done[0]}/{len(tasks)}  {el:.0f}s  {done[0]/max(el,1):.1f}/s", flush=True)

    # 落盘 per-sample
    raw = OUT_ROOT / "turn1_hld_eval_raw.jsonl"
    with open(raw, "w") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    print(f"raw -> {raw}")

    # 聚合: per-question mean±std, headline, per-cls, cross-ckpt
    summary = aggregate(rows, tokens)
    sfile = OUT_ROOT / "turn1_hld_eval_summary.json"
    sfile.write_text(json.dumps(summary, ensure_ascii=False, indent=2))
    print(f"summary -> {sfile}")
    print_summary(summary)


def _agg(vals):
    vals = [v for v in vals if v is not None]
    if not vals:
        return None
    n = len(vals)
    mean = sum(vals) / n
    var = sum((v - mean) ** 2 for v in vals) / max(n - 1, 1)
    return {"n": n, "mean": mean, "std": var ** 0.5}


def aggregate(rows, tokens):
    by = defaultdict(lambda: defaultdict(list))  # by[ckpt][metric] -> list over all samples
    byq = defaultdict(lambda: defaultdict(list))  # byq[(ckpt,token)][metric]
    for r in rows:
        ck = r["ckpt"]; tok = r["token"]
        for m in ("rubric_score", "cons_dir", "cons_speed", "cons_full",
                 "dir_ok", "speed_ok", "full_ok", "mcq_correct"):
            if m in r and r[m] is not None:
                by[ck][m].append(float(r[m]))
                byq[(ck, tok)][m].append(float(r[m]))
    out = {"per_ckpt": {}, "per_cls": {}}
    for ck in CKPTS:
        o = {}
        for m, vs in by[ck].items():
            a = _agg(vs)
            if a:
                o[m] = a
        # per-question mean (n=8 mean) then mean over questions + std across questions
        for m in ("rubric_score", "cons_dir", "cons_speed", "cons_full",
                 "dir_ok", "speed_ok", "full_ok", "mcq_correct"):
            qmeans = []
            for tok in tokens:
                vs = byq.get((ck, tok), {}).get(m)
                if vs:
                    qmeans.append(sum(vs) / len(vs))
            if qmeans:
                o.setdefault("per_question", {})[m] = _agg(qmeans)
        out["per_ckpt"][ck] = o
    # per-cls (用辅轨+主轨, 按 ckpt 分, 跳过 base)
    bycls = defaultdict(lambda: defaultdict(list))  # bycls[(ckpt,cls)][metric]
    for r in rows:
        if r["ckpt"] == CKPTS[0]:
            continue
        c = r.get("cls") or "?"
        for m in ("cons_dir", "cons_speed", "cons_full", "dir_ok", "speed_ok", "full_ok"):
            if r.get(m) is not None:
                bycls[(r["ckpt"], c)][m].append(float(r[m]))
    for (ck, c), mm in bycls.items():
        out["per_cls"].setdefault(ck, {})[c] = {m: _agg(vs) for m, vs in mm.items() if _agg(vs)}
    return out


def print_summary(s):
    print("\n" + "=" * 70 + "\nHEADLINE (per-question mean ± std across questions)")
    hdr = f"{'ckpt':<14} {'rubric':<16} {'cons_dir':<16} {'cons_speed':<16} {'cons_full':<16} {'bucket_dir':<16} {'bucket_spd':<16} {'bucket_full':<16} {'turn2_acc':<14}"
    print(hdr)
    for ck in CKPTS:
        o = s["per_ckpt"].get(ck, {})
        pq = o.get("per_question", {})

        def fmt(m):
            a = pq.get(m) or o.get(m)
            if not a:
                return "—"
            return f"{a['mean']:.3f}±{a['std']:.3f}"
        print(f"{ck:<14} {fmt('rubric_score'):<16} {fmt('cons_dir'):<16} {fmt('cons_speed'):<16} "
              f"{fmt('cons_full'):<16} {fmt('dir_ok'):<16} {fmt('speed_ok'):<16} {fmt('full_ok'):<16} {fmt('mcq_correct'):<14}")
    print("\nper-cls (per-ckpt, per-question mean):")
    for ck in CKPTS:
        if ck == CKPTS[0] or ck not in s["per_cls"]:
            continue
        print(f"  [{ck}]")
        for c, mm in s["per_cls"][ck].items():
            line = f"    {c:<18} " + " ".join(f"{k}={v['mean']:.3f}" for k, v in mm.items())
            print(line)


if __name__ == "__main__":
    main()
