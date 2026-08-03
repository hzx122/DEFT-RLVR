#!/usr/bin/env python3
"""给因果 MCQ RL jsonl 补 extra_info.rubric_criteria(每题一个定制打分模版)。

用当前启动的 rubric model(397B Qwen3.5-397B-A17B VLM judge) 作「prompt 标注者」, 走 text-only + 无
轨迹分支: 对每题只看 题目 + ego 状态(**不发帧、不给 oracle 轨迹**), 合成一个自包含、二值可核、带
权重的 criteria 集合(OnlineRubrics arXiv:2510.07284 Figure 13 合成 schema)。rollout 时 reward 读
这个 criteria 集合用 perquestion text-only grader(Figure 10 PRESENT/NOT_PRESENT) 封装 CoT 打分,
替换静态 4 轴 → 根治 rubric 打分不稳定。

数据侧场景帧为 3 路×4=12 帧(见 add_frame_paths_to_rl_data.py / build_causal_mcq_rl_data.py,
num-frames-per-camera=4; 曾默认 3 取末 3 丢 00.jpg 致 9 帧); 本标注阶段 text-only, 不向标注者发帧。
grader 也是 text-only(reward 侧 GRADER_SYSTEM_TEXT_ONLY), 故 criteria 必须 CoT 文本可核, 不得引用
选项字母。

关键约束(区别于论文): criteria 必须 GT-盲、只评 CoT 过程质量(grounding/无幻觉/具体性/一致性/抗
gaming), 不评最终选项对错——correct 已由逐字 FINAL_CHOICE==oracle 信号承担并相乘, rubric 再锚定
oracle 会 double-count 且重新引入 GT 泄漏→因果幻觉。本脚本的标注 system prompt 把这条钉死。

后处理器模式(镜像 add_frame_paths_to_rl_data.py): 逐行读 frames_all jsonl → 调 judge 标注 → 注入
extra_info.rubric_criteria → 写新 rubrics jsonl, 其余字段逐字不变。HTTP/重试/round-robin 复用
tools/reward/judge_client.chat_with_retry。断点续跑(按 token 跳过已标注行)。

零 blast radius: 新文件 + 新 jsonl 产物, 不碰现有 frames jsonl, 不影响其他任务。
"""
from __future__ import annotations

import argparse
import json
import os
import re
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from tools.reward.judge_client import chat_with_retry, parse_judge_urls, reward_round_robin  # noqa: E402

# ---------------- 标注 prompt(rubric model 作 annotator, text-only + 无轨迹) ----------------
# 标注者只看题目 + ego 状态(不发帧、不给 GT 轨迹), 写"正确 CoT 应含什么"的二值 criteria。grader 也是
# text-only(GT-盲、只看 CoT 文本), 故 criteria 必须 CoT 文本可核, 不得引用选项字母/帧。原看帧+GT 轨迹
# 分支(ANNOTATOR_SYSTEM 看轨迹版 / _gt_trajectory_text / _build_annotator_messages 发帧版)已移除:
# text-only grader 看不到帧, 原分支既要求 criteria 锚定"帧里可见物体"又要求盲 grader 只看 CoT+帧,
# 自相矛盾; 统一改为题目/ego 文本可核, 标注与打分两侧成对一致。
ANNOTATOR_SYSTEM = (
    "You are an expert rubric author for autonomous-driving causal reasoning. You are given ONLY the "
    "task question and the ego state (as text) — you do NOT see any frames and you are NOT told the "
    "ground-truth trajectory. Your job is to write a self-contained set of binary, checkable "
    "evaluation criteria describing what a CORRECT, well-reasoned chain-of-thought (CoT) should "
    "contain for this scene. The grader who scores a candidate CoT against your criteria will see "
    "ONLY the CoT text (no frames, no trajectory) — so each criterion must be verifiable from the "
    "CoT text alone.\n"
    "CRITICAL CONSTRAINTS:\n"
    "1. QUESTION-ALIGNED: Base every criterion on what the task question asks and the ego state "
    "given. Criteria should reward reasoning that addresses the causal question posed (e.g. "
    "identifies the cause/effect the question is about, reasons about the relevant ego motion). Do "
    "NOT reference any future trajectory or any option letter as the answer — you do not know it.\n"
    "2. CONCRETE & TEXT-CHECKABLE: Each criterion must reference a concrete cue stated in the task "
    "question or the ego state (a specific agent/vehicle/pedestrian/lane/traffic-light/road-feature, "
    "or the ego speed/heading that the question mentions), and be checkable by reading whether the "
    "CoT text mentions/omits it. Generic criteria like 'is specific' or 'is coherent' are FORBIDDEN; "
    "replace with a concrete text-checkable cue.\n"
    "3. REASONING FIDELITY: Criteria should reward reasoning that is faithful to the question and "
    "ego state, free of invented/unsupported scene facts, internally consistent, and relevant to the "
    "task — not just fluency.\n"
    "4. ANTI-GAMING: Include 1-2 criteria that guard against reward-hacking, phrased as GOOD "
    "behavior with a POSITIVE weight — e.g. 'avoids inventing scene facts not supported by the "
    "question or ego state', 'avoids filler self-praise such as I am confident', 'avoids switching "
    "language mid-response'. These are PRESENT (earn the weight) when the CoT does NOT do the bad "
    "thing, NOT_PRESENT when it does.\n"
    "RUBRIC PRINCIPLES (from OnlineRubrics): Mutually Exclusive & Collectively Exhaustive; each "
    "criterion Atomic (one idea); Binary (yes/no); Self-contained. 6-10 criteria. Weights are "
    "POSITIVE integers 1-10 (NO negative weights — the paper's synthetic rubrics are positive-only; "
    "anti-gaming is phrased as positive good-behavior criteria above).\n"
    "Output ONLY a JSON object, no code fence, no extra prose:\n"
    '{"initial_reasoning": "brief", "rubrics": [{"criterion": "text", "weight": int}, ...]}'
)


def _question_text(record: dict) -> str:
    """取 turn-1 题目文本(prompt 是 chat list, user content 即题目)。"""
    prompt = record.get("prompt") or []
    if isinstance(prompt, list):
        for msg in reversed(prompt):
            if isinstance(msg, dict) and msg.get("role") == "user":
                c = msg.get("content")
                if isinstance(c, str):
                    return c
                if isinstance(c, list):  # 多模态 content, 取 text 段
                    return "\n".join(p.get("text", "") for p in c if isinstance(p, dict) and p.get("type") == "text")
    return ""


def _build_annotator_messages(record: dict, system_prompt: str | None = None) -> list[dict[str, Any]]:
    """OpenAI chat: system + user(题目 + ego状态), text-only + 无轨迹: 不注入 GT 轨迹, 不注入帧。

    criteria 走同一 _parse_criteria + perquestion text-only grader(reward 侧 GRADER_SYSTEM_TEXT_ONLY,
    配 _build_grader_messages_text_only), grader 侧零改动, 产物可被现有 reward 直接消费。
    system_prompt=None 用模块默认 ANNOTATOR_SYSTEM; 传字符串则覆盖(用于离线 prompt 迭代)。
    """
    sys_prompt = system_prompt if system_prompt is not None else ANNOTATOR_SYSTEM
    ei = record.get("extra_info") or {}
    ego = (
        f"Ego state: velocity_norm={ei.get('velocity_norm')}, cv_gap={ei.get('cv_gap')}."
        if ei.get("velocity_norm") is not None else ""
    )
    q = _question_text(record)
    text = (
        f"Task question (turn-1, the student has NOT seen any options yet):\n{q}\n\n"
        f"{ego}\n\n"
        "Now author the rubric criteria for evaluating a candidate CoT about this scene, following "
        "the system constraints. Output the JSON object."
    )
    user: list[dict[str, Any]] = [{"type": "text", "text": text}]
    return [
        {"role": "system", "content": sys_prompt},
        {"role": "user", "content": user},
    ]


def _parse_criteria(text: str) -> list[dict[str, Any]] | None:
    """抓 JSON 的 rubrics 数组 -> [{"criterion":str,"weight":int}, ...]; 无有效项 → None。

    兼容 ```json 包裹与多余散文。weight 强转 int, 非法丢弃; criterion 必须是非空 str。
    """
    if not text:
        return None
    import json as _json

    t = text.strip()
    m = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", t, re.DOTALL)
    raw = m.group(1) if m else t
    s, e = raw.find("{"), raw.rfind("}")
    if s < 0 or e <= s:
        return None
    try:
        obj = _json.loads(raw[s : e + 1])
    except Exception:
        return None
    rubrics = obj.get("rubrics") if isinstance(obj, dict) else None
    if not isinstance(rubrics, list) or not rubrics:
        return None
    out: list[dict[str, Any]] = []
    for r in rubrics:
        if not isinstance(r, dict):
            continue
        c = r.get("criterion")
        if not isinstance(c, str) or not c.strip():
            continue
        try:
            w = int(r.get("weight", 1))
        except (TypeError, ValueError):
            continue
        out.append({"criterion": c.strip(), "weight": w})
    return out if out else None


def _annotate_one(
    record: dict, urls: list[str], model: str, timeout: float, retry_interval: float, max_attempts: int,
    system_prompt: str | None = None,
) -> tuple[str, list[dict[str, Any]] | None, str]:
    """返回 (token, criteria_or_None, err)。criteria=None 表示标注失败(reward 侧兜底 fallback)。

    system_prompt=None 用模块默认 ANNOTATOR_SYSTEM; 传字符串覆盖(离线 prompt 迭代用)。
    """
    ei = record.get("extra_info") or {}
    token = str(ei.get("token") or ei.get("id") or record.get("id") or "")
    payload = {
        "model": model,
        "messages": _build_annotator_messages(record, system_prompt),
        "temperature": 0.3,   # 离线一次性、要可复现
        "top_p": 0.9,
        "max_tokens": 1024,   # criteria 生成比 4 轴打分长
        "stream": False,
        "chat_template_kwargs": {"enable_thinking": False},
    }
    parsed, err = chat_with_retry(
        urls, payload,
        timeout=timeout, retry_interval=retry_interval, max_attempts=max_attempts,
        parse_fn=_parse_criteria,
        rr=reward_round_robin(),
        tag="annotate",
        log_fn=lambda m: print(f"[annotate] {m}", flush=True),
    )
    return token, parsed, err


def _load_done_tokens(out_path: Path) -> set[str]:
    """续跑: 读已写输出的 token 集合。"""
    done: set[str] = set()
    if not out_path.exists():
        return done
    with out_path.open("r", encoding="utf-8") as fh:
        for ln in fh:
            if not ln.strip():
                continue
            try:
                r = json.loads(ln)
                t = str((r.get("extra_info") or {}).get("token") or r.get("id") or "")
                if t:
                    done.add(t)
            except Exception:
                continue
    return done


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", required=True, help="frames_all jsonl(已有 frame_paths/options_prompt/ego)")
    ap.add_argument("--output", required=True, help="输出 rubrics jsonl(同内容 + extra_info.rubric_criteria)")
    ap.add_argument("--judge-urls", default=os.environ.get("CAUSAL_MCQ_JUDGE_URLS", ""),
                    help="逗号分隔 judge host:port; 默认读 env CAUSAL_MCQ_JUDGE_URLS")
    ap.add_argument("--judge-model", default=os.environ.get("CAUSAL_MCQ_JUDGE_MODEL", "default"))
    ap.add_argument("--timeout", type=float, default=float(os.environ.get("CAUSAL_MCQ_JUDGE_TIMEOUT", "60")))
    ap.add_argument("--retry-interval", type=float, default=2.0)
    ap.add_argument("--max-attempts", type=int, default=10)
    ap.add_argument("--workers", type=int, default=128)
    ap.add_argument("--smoke", action="store_true", help="只跑前 N 条(配合 --n)验 prompt 质量")
    ap.add_argument("--n", type=int, default=0, help="只处理前 N 条(0=全量)")
    args = ap.parse_args()

    urls = parse_judge_urls(args.judge_urls)
    if not urls:
        raise SystemExit("ERROR: --judge-urls 或 env CAUSAL_MCQ_JUDGE_URLS 必须提供")
    # 同步到 env: chat_with_retry(rr=reward_round_robin()) 内部读 env 建 HealthGatedPicker
    # (健康门防死锁, 优于纯轮询); 不设则 reward_round_robin() 拿到空 urls → fallback。
    os.environ["CAUSAL_MCQ_JUDGE_URLS"] = args.judge_urls
    print(f"judge_urls = {urls}\nmodel={args.judge_model} workers={args.workers} "
          f"timeout={args.timeout} max_attempts={args.max_attempts}", flush=True)

    in_path = Path(args.input)
    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    records: list[dict] = []
    with in_path.open("r", encoding="utf-8") as fh:
        for ln in fh:
            if ln.strip():
                records.append(json.loads(ln))
    if args.n:
        records = records[: args.n]
    print(f"input records: {len(records)}", flush=True)

    # 续跑
    done = _load_done_tokens(out_path)
    if done:
        print(f"resume: 已标注 {len(done)} 条, 跳过", flush=True)
    todo = [r for r in records if str((r.get("extra_info") or {}).get("token") or r.get("id") or "") not in done]
    print(f"todo: {len(todo)}", flush=True)
    if not todo:
        print("nothing to do."); return

    if args.smoke:
        print("[smoke] 标注质量抽查: 每条打印 criteria, 检查是否场景锚定/GT盲/二值可核/有抗gaming负权", flush=True)

    write_lock = threading.Lock()
    n_ok = n_fail = 0
    t0 = time.time()

    def _flush(rec: dict, criteria: list[dict[str, Any]] | None, err: str) -> None:
        nonlocal n_ok, n_fail
        ei = rec.setdefault("extra_info", {}) if isinstance(rec.get("extra_info"), dict) else {}
        if criteria:
            ei["rubric_criteria"] = criteria
            ei["rubric_annotate_fail"] = 0
            n_ok += 1
        else:
            ei["rubric_criteria"] = []
            ei["rubric_annotate_fail"] = 1
            ei["rubric_annotate_error"] = err
            n_fail += 1
        with write_lock:
            with out_path.open("a", encoding="utf-8") as fh:
                fh.write(json.dumps(rec, ensure_ascii=False) + "\n")

    with ThreadPoolExecutor(max_workers=args.workers) as ex:
        futs = {
            ex.submit(_annotate_one, r, urls, args.judge_model, args.timeout,
                      args.retry_interval, args.max_attempts): r
            for r in todo
        }
        for i, fut in enumerate(as_completed(futs)):
            rec = futs[fut]
            try:
                token, criteria, err = fut.result()
            except Exception as exc:
                token = str((rec.get("extra_info") or {}).get("token") or rec.get("id") or "")
                criteria, err = None, f"{type(exc).__name__}: {exc}"
            _flush(rec, criteria, err)
            if args.smoke and criteria:
                ws = [c.get("weight") for c in criteria]
                print(f"\n[smoke] token ...{token[-12:]}: {len(criteria)} criteria, weights={ws}", flush=True)
                for c in criteria:
                    print(f"   w={c['weight']:>3}  {c['criterion']}", flush=True)
            if (i + 1) % 50 == 0 or (i + 1) == len(todo):
                el = time.time() - t0
                print(f"  ...{i+1}/{len(todo)} done, ok={n_ok} fail={n_fail} "
                      f"({(i+1)/el:.1f} rec/s, elapsed {el:.0f}s)", flush=True)

    el = time.time() - t0
    print(f"\n== annotate done == {n_ok+n_fail}/{len(todo)} in {el:.0f}s "
          f"({(n_ok+n_fail)/el:.1f} rec/s)", flush=True)
    print(f"  ok={n_ok}  fail={n_fail}  -> {out_path}", flush=True)
    if n_fail:
        print(f"  失败行标 rubric_annotate_fail=1, reward 侧 fallback 纯正确率(事后可补标)", flush=True)


if __name__ == "__main__":
    main()
