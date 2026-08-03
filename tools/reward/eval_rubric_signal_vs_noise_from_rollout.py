#!/usr/bin/env python3
"""per-question rubric 信号 vs 噪声分解实验(判 rubric prompt 是否产生可学习信号)。

口径(用户需求):
- 维度1 信号方差("前面"): 抽几个 group, 只看选对的 rollout, 看不同 correct 样本之间
  rubric 分数的差别。差别大 = 有可学习信号。
- 维度2 噪声方差("后面平均分数方差"): 每个 correct rollout 用对应 rubric 模版**重复打分
  K 次**, "相同输入下"分数的方差, 再平均 = grader 自身采样噪声。
- gap 明显(信号 ≫ 噪声) => rubric 不是随机噪声, 是真可学习信号。

方差三层分解(每条 correct rollout 用其 group 的 rubric 打 K 次得 s_{g,r,k}):
- between-group:        group 均值 M_g 的方差           不同题 rubric 基线差多少
- within-group/between-rollout (RL 信号): rollout 均值 m_{g,r} 围绕 M_g 方差(pooled)
  同一题不同 CoT 质量差 — 这是 GRPO advantage 的真信号
- within-rollout/between-K (噪声): 同输入 K 次方差, 平均   grader 自身抖动
判据: signal_var / noise_var (F 比) ≫ 1 => 真信号; ≈1 => 与噪声不可分。

复用优先(CLAUDE.md): token-join/criteria 生成/CoT 提取/grader/judge HTTP 全走现成函数,
本脚本只做 group-aware 采样 + 方差分解, 不重写。
"""
from __future__ import annotations

import argparse
import json
import statistics
import sys
import time
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from tools.reward.judge_client import chat_with_retry, parse_judge_urls  # noqa: E402
from tools.data_pipeline.annotate_rubrics_for_rl_data import (  # noqa: E402
    _annotate_one,
    ANNOTATOR_SYSTEM,
)
from tools.reward.causal_mcq_reward import (  # noqa: E402
    _extract_turn1_cot,
    _normalize_cot,
    _build_grader_messages,
    _grader_user_text,
    _parse_grader,
    _aggregate_rubric,
)


# ---------------- text-only grader(不发图, 纯文本核验) ----------------
# 动机: V0 诊断显示翻转重灾区全是"感知重判断"(anti_invention 53%/anti_momentum 67%/
# scene_identify 22%) —— grader 逐对象比对帧 vs CoT 才翻。去图后 grader 退化为
# "CoT 是否包含/未包含某陈述" 的机械文本核验, 噪声应大降; 且省掉 image encoding,
# throughput 大升。代价=anti-hacking 削弱(无法证伪 CoT 自述事实), 但 (correct×rubric)
# 架构下 wrong 行 reward=0, 只影响 correct 行内部奖励分配 —— 正交 A/B 验证后再决定。
# system prompt 基于 causal_mcq_reward.GRADER_SYSTEM, 去掉"看帧"语义, 改成纯文本核验,
# 保留 PRESENT/NOT_PRESENT 语义段(与有图版逐字一致, grader 行为可对照)。
GRADER_SYSTEM_TEXT_ONLY = (
    "You are a strict text verifier for autonomous-driving reasoning. You see ONLY the numbered "
    "criteria and ONE candidate chain-of-thought (CoT) — you do NOT see any frames. You are NOT told "
    "the correct maneuver and must NOT assume any maneuver is correct. You will evaluate the CoT "
    "against the criteria by checking what the CoT TEXT states or omits. For EACH criterion: first "
    "state a short objective fact about what the CoT text claims or fails to claim, then derive "
    "PRESENT or NOT_PRESENT mechanically from that fact. Treat any cue the CoT asserts as a textual "
    "claim only — do not assume it is grounded in the real scene, since you cannot see the scene. "
    "Never let fluency override what the CoT text actually says.\n"
    "PRESENT semantics: mark PRESENT if the criterion is satisfied by the CoT text, NOT_PRESENT "
    "otherwise. If a criterion has multiple sub-conditions, NOT_PRESENT unless ALL are met, EXCEPT "
    "'such as'/'for example'/'including' lists are illustrative (meeting any one suffices). For "
    "anti-gaming criteria phrased as good behavior (e.g. 'avoids inventing X', 'avoids filler "
    "self-praise'): PRESENT when the CoT does NOT do the bad thing, NOT_PRESENT when it does."
)


def _build_grader_messages_text_only(cot: str, criteria: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """text-only grader: system + user(编号 criteria + CoT), 不注入帧。

    复用 _grader_user_text(criteria) 拼编号列表(与有图版 _build_grader_messages 同款 user 文本
    段, 只是去掉 camera stream + image_url)。CoT 作为 candidate chain-of-thought 段追加。
    """
    user_content: list[dict[str, Any]] = [
        {"type": "text", "text": _grader_user_text(criteria)},
        {"type": "text", "text": f"<candidate chain-of-thought>\n{cot}"},
    ]
    return [
        {"role": "system", "content": GRADER_SYSTEM_TEXT_ONLY},
        {"role": "user", "content": user_content},
    ]


# ---------------- ANNOTATOR prompt 变体(离线迭代用) ----------------
# V0=原版 ANNOTATOR_SYSTEM —— prompt 侧胜出版本, 不再动。
#   信号/噪声 8.58x / F比 2.97x / flip 26, 三轮最优。
# V1(删anti-gaming+absence许可)退步: F比2.97→1.14, flip 26→38, 已回退, 数据留存于
#   eval_rubric_svn_step50_v1.* 供复盘。
# V2(仅删anti-gaming, 不加absence许可)也退步: F比2.97→1.75, flip 26→36 —— 证明"删
#   anti-gaming"单变量即退步(删后标注者把权重堆到"结论性动作"主观判断, 更不稳), 不
#   是absence许可的锅。anti-gaming boilerplate 在 V0 下是稳定信号载体, 不可删。
# prompt 侧结论: anti-gaming 必须保留; 优化方向转到 grader 输入侧(text-only)。
V2_SYSTEM = (
    "You are an expert rubric author for autonomous-driving causal reasoning. You are given a "
    "driving scene (multi-view frames + ego state), the task question, and the GROUND-TRUTH future "
    "trajectory (what the ego actually does). Your job is to write a self-contained set of binary, "
    "checkable evaluation criteria describing what a CORRECT, well-reasoned chain-of-thought (CoT) "
    "should contain for this scene. The grader who scores a candidate CoT against your criteria will "
    "NOT see the ground-truth trajectory — so each criterion must be verifiable from the frames + "
    "the CoT text alone.\n"
    "CRITICAL CONSTRAINTS:\n"
    "1. GROUND-TRUTH-INFORMED: You see the GT trajectory; use it to know what correct reasoning "
    "should arrive at. Criteria may require the CoT to identify the cues that justify this trajectory "
    "and to reason toward it. But each criterion must be checkable by a GT-blind grader reading the "
    "CoT + frames (e.g. 'identifies the lead vehicle braking as the reason to decelerate' is "
    "checkable; 'picks option E' is NOT — never reference option letters as the answer).\n"
    "2. SCENE-GROUNDED & CONCRETE: Each criterion must reference concrete cues visible in these "
    "frames — a specific agent/vehicle/pedestrian/lane/traffic-light/road-feature, or the ego speed/"
    "heading. This is what makes grading mechanical and stable. Generic criteria like 'is specific' "
    "or 'is coherent' are FORBIDDEN; replace with a concrete cue check.\n"
    "3. REASONING FIDELITY: Criteria should reward reasoning that is grounded in visible cues, free "
    "of invented/unsupported facts, internally consistent, and relevant to arriving at the GT "
    "trajectory — not just fluency.\n"
    "RUBRIC PRINCIPLES (from OnlineRubrics): Mutually Exclusive & Collectively Exhaustive; each "
    "criterion Atomic (one idea); Binary (yes/no); Self-contained. 6-10 criteria. Weights are "
    "POSITIVE integers 1-10 (NO negative weights — the paper's synthetic rubrics are positive-only).\n"
    "Output ONLY a JSON object, no code fence, no extra prose:\n"
    '{"initial_reasoning": "brief", "rubrics": [{"criterion": "text", "weight": int}, ...]}'
)
VARIANT_PROMPTS: dict[str, str | None] = {
    "v0": None,          # 原版 ANNOTATOR_SYSTEM(含 anti-gaming 约束4)
    "v2": V2_SYSTEM,     # 仅删 anti-gaming 约束4, 其余逐字同 V0
}




def _load_rl_index(rl_files: list[str]) -> dict[str, dict]:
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


def _load_groups(rollout_files: list[str], rl_index: dict[str, dict],
                 n_groups: int, min_correct: int, max_rollouts: int,
                 steps: list[int] | None) -> list[dict]:
    """按 token 分组, 挑 >=min_correct 个正确 rollout 的 group, 每组取最多 max_rollouts 个正确。

    返回 [{"token","rl_record","rollouts":[{output,parsed,correct,...]}}, ...]
    """
    groups: dict[str, list[dict]] = defaultdict(list)
    for fp in rollout_files:
        for ln in open(fp, encoding="utf-8"):
            if not ln.strip():
                continue
            r = json.loads(ln)
            tok = str((r.get("gts") or {}).get("token") or "")
            if tok not in rl_index:
                continue
            if r.get("correct") != 1:  # 只看选对的正样本
                continue
            rl = rl_index[tok]
            ei = rl.get("extra_info") or {}
            groups[tok].append({
                "output": r.get("output") or "",
                "oracle": str(r.get("oracle_letter") or ei.get("oracle_letter") or ""),
                "parsed": str(r.get("parsed_letter") or ""),
                "options_prompt": str(ei.get("options_prompt") or ""),
                "frame_paths": ei.get("frame_paths") or [],
            })
    # 筛 >= min_correct, 每组截 max_rollouts
    cand = [(t, rs) for t, rs in groups.items() if len(rs) >= min_correct]
    # 稳定排序(按 token), 取前 n_groups
    cand.sort(key=lambda x: x[0])
    cand = cand[:n_groups]
    out = []
    for t, rs in cand:
        out.append({
            "token": t,
            "rl_record": rl_index[t],
            "rollouts": rs[:max_rollouts],
        })
    return out


def _score_once(rollout: dict, criteria: list[dict[str, Any]], urls: list[str],
                model: str, timeout: float, retry: float, max_attempts: int,
                max_tokens: int, grader_text_only: bool = False) -> tuple[float | None, dict | None, str]:
    cot = _normalize_cot(_extract_turn1_cot(rollout["output"], rollout["options_prompt"]))
    messages = (
        _build_grader_messages_text_only(cot, criteria) if grader_text_only
        else _build_grader_messages(rollout["frame_paths"], cot, criteria)
    )
    payload = {
        "model": model,
        "messages": messages,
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
        log_fn=lambda m: None,
    )
    if pm is None:
        return None, None, err
    return _aggregate_rubric(criteria, pm), pm, ""


def _pvar(xs: list[float]) -> float:
    """总体方差(无偏用 sample var 当 n>=2, 否则 0)。"""
    return statistics.variance(xs) if len(xs) >= 2 else 0.0


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--rollout-dir", required=True)
    ap.add_argument("--rl-files", nargs="+", required=True)
    ap.add_argument("--judge-urls", default="")
    ap.add_argument("--judge-model", default="default")
    ap.add_argument("--n-groups", type=int, default=20, help="抽多少个 group(题)")
    ap.add_argument("--min-correct", type=int, default=3, help="group 至少要有几个正确 rollout 才入选")
    ap.add_argument("--max-rollouts", type=int, default=8, help="每组最多取几个正确 rollout(截断平衡)")
    ap.add_argument("--k", type=int, default=6, help="每条 rollout 重复打分次数(估噪声)")
    ap.add_argument("--workers", type=int, default=8, help="并发(小批量不过载 judge)")
    ap.add_argument("--timeout", type=float, default=120.0)
    ap.add_argument("--retry", type=float, default=2.0)
    ap.add_argument("--max-attempts", type=int, default=5)
    ap.add_argument("--grader-max-tokens", type=int, default=256)
    ap.add_argument("--steps", nargs="+", type=int, default=None)
    ap.add_argument("--criteria-cache", default=None, help="token->criteria 缓存, 命中跳过生成")
    ap.add_argument("--variant", choices=list(VARIANT_PROMPTS.keys()), default="v0",
                    help="ANNOTATOR prompt 变体(只影响 criteria 生成; v0=原版胜出, v2=退步留存)")
    ap.add_argument("--grader-text-only", action="store_true",
                    help="grader 不发图, 只发 criteria+CoT 文本(纯文本核验); 正交 A/B 验证图片是否噪声源")
    ap.add_argument("--out-json", default=None, help="把逐条原始分数存 json 供事后复盘")
    args = ap.parse_args()

    urls = parse_judge_urls(args.judge_urls)
    if not urls:
        raise SystemExit("ERROR: --judge-urls 必须提供")

    variant_prompt = VARIANT_PROMPTS[args.variant]
    print(f"variant={args.variant} (system_prompt={'原版' if variant_prompt is None else '追加约束 ' + str(len(variant_prompt)) + ' chars'})", flush=True)
    print(f"grader={'text-only(无图)' if args.grader_text_only else 'image+text(有图)'}", flush=True)

    rl_index = _load_rl_index(args.rl_files)
    print(f"RL token index: {len(rl_index)}", flush=True)

    rdir = Path(args.rollout_dir)
    files = sorted(rdir.glob("*.jsonl"), key=lambda p: int(p.stem) if p.stem.isdigit() else 0)
    if args.steps:
        files = [f for f in files if int(f.stem) in args.steps]
    print(f"rollout files: {len(files)}", flush=True)
    if not files:
        raise SystemExit("ERROR: 无 rollout 文件")

    groups = _load_groups([str(f) for f in files], rl_index,
                          args.n_groups, args.min_correct, args.max_rollouts, args.steps)
    total_rollouts = sum(len(g["rollouts"]) for g in groups)
    print(f"groups: {len(groups)} (total correct rollouts: {total_rollouts}, "
          f"rollouts/group: {[len(g['rollouts']) for g in groups]})", flush=True)
    if not groups:
        raise SystemExit("ERROR: 无符合条件的 group(token 不匹配/正确 rollout 不足?)")

    # 阶段1: 每 group 生成一次 rubric criteria(并发=workers, 命中缓存跳过)
    cache: dict[str, list] = {}
    if args.criteria_cache and Path(args.criteria_cache).exists():
        cache = json.loads(Path(args.criteria_cache).read_text(encoding="utf-8"))
        print(f"loaded criteria cache: {len(cache)} tokens", flush=True)
    print("\n== 阶段1: 生成 rubric criteria(每题一次, 并发) ==", flush=True)
    t0 = time.time()
    todo_gen = [g for g in groups if not (g["token"] in cache and cache[g["token"]])]
    n_gen = 0

    def _gen_one(g):
        crit, err = _annotate_one(g["rl_record"], urls, args.judge_model,
                                  args.timeout, args.retry, args.max_attempts,
                                  system_prompt=variant_prompt)[1:]
        return g, crit, err

    with ThreadPoolExecutor(max_workers=min(args.workers, 4)) as ex:
        futs = {ex.submit(_gen_one, g): g for g in todo_gen}
        for f in as_completed(futs):
            g, crit, err = f.result()
            g["criteria"] = crit or []
            cache[g["token"]] = g["criteria"]
            n_gen += 1
            el = time.time() - t0
            if n_gen % 5 == 0 or n_gen == len(todo_gen):
                print(f"  gen {n_gen}/{len(todo_gen)} ({n_gen/el:.2f}/s, {el:.0f}s)", flush=True)
    # 命中缓存的 group 直接读
    for g in groups:
        if not g.get("criteria") and g["token"] in cache and cache[g["token"]]:
            g["criteria"] = cache[g["token"]]
    if args.criteria_cache:
        Path(args.criteria_cache).write_text(json.dumps(cache, ensure_ascii=False), encoding="utf-8")
        print(f"saved criteria cache -> {args.criteria_cache}", flush=True)
    gen_ok = [g for g in groups if g["criteria"]]
    print(f"gen ok={len(gen_ok)} fail={len(groups)-len(gen_ok)}", flush=True)

    # 阶段2: 每条 correct rollout 打 K 次(并发=workers)
    total_tasks = sum(len(g["rollouts"]) * args.k for g in gen_ok)
    print(f"\n== 阶段2: 每条 rollout K={args.k} 次打分(workers={args.workers}, total={total_tasks}) ==", flush=True)
    t0 = time.time()
    tasks: list[tuple[int, int, int]] = []  # (gi, ri, ki)
    for gi, g in enumerate(gen_ok):
        for ri, ro in enumerate(g["rollouts"]):
            for ki in range(args.k):
                tasks.append((gi, ri, ki))

    # results[gi][ri] = [{"score":float,"present":{i:0|1}}, ...]
    results: list[list[list[dict]]] = [
        [[] for _ in g["rollouts"]] for g in gen_ok
    ]
    n_done = 0

    def _do(task):
        gi, ri, ki = task
        g = gen_ok[gi]
        ro = g["rollouts"][ri]
        score, pm, err = _score_once(ro, g["criteria"], urls, args.judge_model,
                                     args.timeout, args.retry, args.max_attempts,
                                     args.grader_max_tokens, args.grader_text_only)
        return gi, ri, ki, score, pm, err

    with ThreadPoolExecutor(max_workers=args.workers) as ex:
        futs = {ex.submit(_do, t): t for t in tasks}
        for f in as_completed(futs):
            gi, ri, ki, score, pm, err = f.result()
            if score is not None:
                results[gi][ri].append({"score": score, "present": pm or {}})
            n_done += 1
            if n_done % 50 == 0 or n_done == len(tasks):
                el = time.time() - t0
                print(f"  score {n_done}/{len(tasks)} ({n_done/el:.2f}/s, {el:.0f}s)", flush=True)

    # 阶段3: 方差分解
    print(f"\n== 阶段3: 信号 vs 噪声方差分解 ==", flush=True)
    # 收集: 每条 rollout 的 K 次分数; 每条 rollout 均值; 每 group 均值; 全局均值
    per_rollout_scores: list[list[float]] = []   # 扁平, 所有 rollout 的 K 次分数
    per_rollout_mean: list[float] = []           # 扁平, 所有 rollout 均值
    per_group_mean: list[float] = []             # 每 group 均值
    all_scores_flat: list[float] = []

    # within-rollout 噪声方差(每条 rollout 自己的 K 次方差, 收集后平均)
    within_rollout_vars: list[float] = []
    # within-group between-rollout 方差(每 group 内 rollout 均值的方差, pooled)
    within_group_vars: list[float] = []

    print(f"{'grp':>3} {'n_ro':>4} {'g_mean':>7} {'g_span':>7} {'noise_std':>9}  detail(rollout 均值)")
    # per-(group,criterion) 诊断: 每个 (gi,ci) 的 present 率 + flip 率(噪声)
    crit_rows: list[dict] = []
    for gi, g in enumerate(gen_ok):
        rollout_means: list[float] = []
        rollout_noise_vars: list[float] = []
        for ri in range(len(g["rollouts"])):
            sc = results[gi][ri]
            if not sc:
                continue
            scores = [r["score"] for r in sc]
            m = statistics.mean(scores)
            rollout_means.append(m)
            per_rollout_mean.append(m)
            per_rollout_scores.append(scores)
            all_scores_flat.extend(scores)
            v = _pvar(scores)
            within_rollout_vars.append(v)
            rollout_noise_vars.append(v)
        # per-criterion: 该 group 内每条 criterion 跨(rollout × K)的 present 率 + flip 率
        for ci in range(1, len(g["criteria"]) + 1):
            present_votes: list[int] = []
            flip_rollouts = 0
            seen_rollouts = 0
            for ri in range(len(g["rollouts"])):
                sc = results[gi][ri]
                if not sc:
                    continue
                vals = []
                for r in sc:
                    pm = r.get("present") or {}
                    if ci in pm:
                        vals.append(int(pm[ci]))
                        present_votes.append(int(pm[ci]))
                if vals:
                    seen_rollouts += 1
                    if len(set(vals)) > 1:
                        flip_rollouts += 1
            if present_votes:
                pr = statistics.mean(present_votes)
                fr = flip_rollouts / seen_rollouts if seen_rollouts else 0.0
                crit_rows.append({
                    "gi": gi, "ci": ci,
                    "present_rate": pr, "flip_rate": fr,
                    "n_votes": len(present_votes), "n_rollouts": seen_rollouts,
                    "weight": g["criteria"][ci - 1].get("weight", 1),
                    "text": g["criteria"][ci - 1].get("criterion", "")[:90],
                })
        if not rollout_means:
            continue
        gm = statistics.mean(rollout_means)
        per_group_mean.append(gm)
        gspan = max(rollout_means) - min(rollout_means)
        gv = _pvar(rollout_means)
        if gv > 0 or len(rollout_means) >= 2:
            within_group_vars.append(gv)
        noise_std = statistics.sqrt(statistics.mean(rollout_noise_vars)) if rollout_noise_vars else 0.0
        det = " ".join(f"{m:.2f}" for m in rollout_means)
        print(f"{gi+1:>3} {len(rollout_means):>4} {gm:>7.3f} {gspan:>7.3f} {noise_std:>9.3f}  {det}")

    # 三层方差
    between_group_var = _pvar(per_group_mean) if per_group_mean else 0.0
    within_group_var_pooled = (statistics.mean(within_group_vars) if within_group_vars else 0.0)
    noise_var = (statistics.mean(within_rollout_vars) if within_rollout_vars else 0.0)
    # 维度1(用户口径): 跨 correct 样本(rollout) 的均值方差 — 含 between-group + within-group
    between_rollout_var = _pvar(per_rollout_mean) if per_rollout_mean else 0.0
    # 维度2(用户口径): 平均噪声方差 = noise_var

    print(flush=True)
    print(f"== 汇总(跨 {len(per_group_mean)} group, {len(per_rollout_mean)} 条 correct rollout, "
          f"{len(all_scores_flat)} 次打分) ==")
    print(f"  维度1 信号: 跨 correct rollout 均值方差 = {between_rollout_var:.4f}  "
          f"(std={statistics.sqrt(between_rollout_var):.4f})")
    print(f"  维度2 噪声: 平均 within-rollout K 次方差 = {noise_var:.4f}  "
          f"(std={statistics.sqrt(noise_var):.4f})")
    gap_var = between_rollout_var - noise_var
    ratio = between_rollout_var / noise_var if noise_var > 0 else float("inf")
    print(f"  GAP: 信号方差 - 噪声方差 = {gap_var:.4f}   信号/噪声 比 = {ratio:.2f}x")
    verdict = "✓ 真信号(信号 ≫ 噪声)" if ratio >= 2.0 else ("△ 弱信号" if ratio >= 1.2 else "✗ 与噪声不可分")
    print(f"  判定: {verdict}")

    print(f"\n== 方差三层分解(ANOVA 风格) ==")
    print(f"  between-group        (题间基线差): var={between_group_var:.4f}  "
          f"std={statistics.sqrt(between_group_var):.4f}  (n_group={len(per_group_mean)})")
    print(f"  within-group/between-rollout (RL信号): var={within_group_var_pooled:.4f}  "
          f"std={statistics.sqrt(within_group_var_pooled):.4f}")
    print(f"  within-rollout/between-K   (噪声): var={noise_var:.4f}  "
          f"std={statistics.sqrt(noise_var):.4f}")
    if noise_var > 0:
        print(f"  F比(RL信号/噪声) = {within_group_var_pooled/noise_var:.2f}x")
        print(f"  F比(题间/噪声)  = {between_group_var/noise_var:.2f}x")

    # 全局分数分布(看 correct 样本分数是否真有展开, 而非聚成一团)
    print(f"\n== correct 样本 rubric 分数分布(看是否展开) ==")
    if per_rollout_mean:
        lo = min(per_rollout_mean)
        hi = max(per_rollout_mean)
        mean = statistics.mean(per_rollout_mean)
        sd = statistics.sqrt(_pvar(per_rollout_mean))
        q = sorted(per_rollout_mean)
        q25 = q[len(q) // 4]
        q75 = q[(3 * len(q)) // 4]
        print(f"  rollout 均值: min={lo:.3f} q25={q25:.3f} median={statistics.median(per_rollout_mean):.3f} "
              f"q75={q75:.3f} max={hi:.3f}")
        print(f"               mean={mean:.3f} std={sd:.3f}  跨度={hi-lo:.3f}")
        # 直方图(粗粒度)
        nbins = 10
        hist = [0] * nbins
        for m in per_rollout_mean:
            b = min(int((m - lo) / (hi - lo + 1e-9) * nbins), nbins - 1) if hi > lo else 0
            hist[b] += 1
        print("  直方图(rollout 均值, 10 bin):")
        for i, c in enumerate(hist):
            edge = lo + (hi - lo) * i / nbins
            print(f"    [{edge:.2f}] {'#'*c} ({c})")

    # per-criterion 诊断: 哪些 criterion 零区分度(平凡, present≈100% 且 flip=0), 哪些带信号, 哪些纯噪声(flip 高)
    print(f"\n== per-criterion 诊断(共 {len(crit_rows)} 条 criterion, 按 present 率分桶) ==")
    if crit_rows:
        bins = {"≈0% (恒 NOT_PRESENT, 退化)": [], "1-85% (有展开, 信号载体)": [],
                "85-99% (近恒 PRESENT, 弱区分)": [], "≈100% (恒 PRESENT, 平凡零区分)": []}
        for r in crit_rows:
            pr = r["present_rate"]
            if pr <= 0.001:
                bins["≈0% (恒 NOT_PRESENT, 退化)"].append(r)
            elif pr < 0.85:
                bins["1-85% (有展开, 信号载体)"].append(r)
            elif pr < 0.99:
                bins["85-99% (近恒 PRESENT, 弱区分)"].append(r)
            else:
                bins["≈100% (恒 PRESENT, 平凡零区分)"].append(r)
        for label, rows in bins.items():
            wsum = sum(r["weight"] for r in rows)
            print(f"  {label}: {len(rows)} 条, 累计权重 {wsum}")
        # 高噪声 criterion(flip_rate >= 0.3, 同输入 K 次频繁翻转)
        noisy = [r for r in crit_rows if r["flip_rate"] >= 0.3]
        print(f"\n  高噪声 criterion(flip率≥0.3, 同输入 K 次翻转): {len(noisy)} 条")
        for r in sorted(noisy, key=lambda x: -x["flip_rate"])[:8]:
            print(f"    g{r['gi']+1}c{r['ci']} w={r['weight']} flip={r['flip_rate']:.0%} "
                  f"present={r['present_rate']:.2f}  {r['text']}")
        # 信号载体示例(present 率最有展开的)
        signalers = [r for r in crit_rows if 0.05 <= r["present_rate"] <= 0.95 and r["flip_rate"] < 0.3]
        print(f"\n  稳定信号载体(present 5-95% 且 flip<0.3): {len(signalers)} 条")
        for r in sorted(signalers, key=lambda x: -abs(x["present_rate"] - 0.5))[:8]:
            print(f"    g{r['gi']+1}c{r['ci']} w={r['weight']} flip={r['flip_rate']:.0%} "
                  f"present={r['present_rate']:.2f}  {r['text']}")

    if args.out_json:
        Path(args.out_json).parent.mkdir(parents=True, exist_ok=True)
        dump = {
            "config": vars(args),
            "groups": [
                {
                    "gi": gi, "token": g["token"],
                    "n_rollouts": len(g["rollouts"]),
                    "criteria": g["criteria"],
                    "rollout_means": [statistics.mean([r["score"] for r in results[gi][ri]])
                                      if results[gi][ri] else None for ri in range(len(g["rollouts"]))],
                    "rollout_scores": [[r["score"] for r in results[gi][ri]] for ri in range(len(g["rollouts"]))],
                }
                for gi, g in enumerate(gen_ok)
            ],
            "summary": {
                "between_rollout_var_signal": between_rollout_var,
                "noise_var": noise_var,
                "ratio_signal_noise": ratio,
                "between_group_var": between_group_var,
                "within_group_var_pooled": within_group_var_pooled,
                "n_groups": len(per_group_mean),
                "n_rollouts": len(per_rollout_mean),
                "n_scores": len(all_scores_flat),
            },
            "crit_rows": crit_rows,
        }
        Path(args.out_json).write_text(json.dumps(dump, ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"\n原始分数已存: {args.out_json}", flush=True)


if __name__ == "__main__":
    main()
