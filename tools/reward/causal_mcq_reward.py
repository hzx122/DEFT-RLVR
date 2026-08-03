"""因果 MCQ two-turn 盲选 RL 的 reward + rubric 观察指标。

判分(20260709 决策: 沿用参考实验 的 score/fallback + 富报告指标契约):
  - score = 训练信号。off 模式 → mcq_correct; rubric 模式(legacy4axis/perquestion) judge 成功
    → mcq_correct * rubric(乘法式复合), judge 失败/超时/无帧 → 回退纯正确率 mcq_correct(非惩罚性 0)。
  - acc = mcq_correct = 纯 0/1 准确率, verl val-core headline(core_var 优先 acc), 训测一致跨 trial 可比。
  - cot_rubric = 纯 rubric 分∈[0,1](judge 对 CoT 四轴/criteria 打分); off/错答/fallback 记 0.0。
  - 模式(env CAUSAL_MCQ_RUBRIC_MODE): off(默认, 纯 correct 不调 judge) / legacy4axis(4 轴 judge) /
    perquestion(每题 criteria grader, criteria 空落 off)。env 须经 Ray runtime_env.env_vars 注入 reward
    worker(见 scripts/verl/grpo_causal_mcq_twoturn.sh), 否则 worker 读默认 off, rubric 静默不生效。

judge 调用: 读 extra_info.frame_paths(已物化 jpg 绝对路径), 给 judge 发 **图片路径**
(file://URL, judge vLLM --allowed-local-media-path / 本地读, 省掉 base64) + CoT 文本。
judge 服务地址由 env CAUSAL_MCQ_JUDGE_URLS(逗号分隔) 指定, round-robin。

设计参考 docs/对着GT标注CoT会诱发因果幻觉... 的 CFS judge(GT-盲/来源盲化), 但 rubric 改为
四轴各 YES/NO + 加权聚合(非 probe 的 0-2)。normalize_cot / 轴名 复用 probe 逻辑(内联, 避免
import probe 顶部的 dataset_utils 依赖)。
"""
from __future__ import annotations

import os
import re
import sys
import time
from typing import Any

# verl get_custom_reward_fn 用 importlib.spec_from_file_location 按文件路径加载本模块,
# 不把本目录加进 sys.path, 故 `from tools.reward.judge_client import ...` 这种绝对包导入
# 在 Ray reward worker 里会 ModuleNotFoundError(见 docs §0/§2.2 后续)。reward 与 judge_client
# 同目录, 把本目录加 sys.path 后改兄弟导入即可, 兼容离线从 repo root 跑的场景。
_HERE = os.path.dirname(os.path.abspath(__file__))
if _HERE not in sys.path:
    sys.path.insert(0, _HERE)

# step-level progress counter (best-effort; no-op if ray 未初始化/不可用)
try:
    from progress_counter import incr as _progress_incr
except Exception:  # pragma: no cover
    _progress_incr = None

# ---------------- 正确率(旧 0/1, 逐字不变) ----------------
_FINAL_CHOICE_RE = re.compile(r"FINAL_CHOICE:\s*([A-Ha-h])")


def _parse_final_choice(text: str) -> str | None:
    matches = _FINAL_CHOICE_RE.findall(text or "")
    if not matches:
        return None
    return matches[-1].upper()


# ---------------- CoT 提取 + 盲化(复用 probe normalize_cot 逻辑, 内联) ----------------
_PART2_TAG = "PART 2 — OPTION MATCH"


def _extract_turn1_cot(solution_str: str, options_prompt: str) -> str:
    """取 turn-1 规划 body: 在 PART 2 标记前截断, 剥注入的 options_prompt 和 turn-2 残留。

    顺序必须先 split 再 replace: options_prompt 注入块与 PART 2 锚点粘连, 先 replace 会
    把锚点一起删, 导致后续 split 不触发、turn-2 推理+user/assistant+FINAL_CHOICE 残留进
    judge 输入, 触发散文 parse_fail。再防御性剥漏进 turn-1 的角色标记和 FINAL_CHOICE 行。
    """
    t = solution_str or ""
    if _PART2_TAG in t:
        t = t.split(_PART2_TAG, 1)[0]
    if options_prompt:
        # 注入段(候选选项文本)可能出现在 response 里, 去掉避免污染 grounding 判分
        t = t.replace(options_prompt, "")
    # 防御: 剥漏进 turn-1 的 turn-2 角色标记和最终选择行(实测这两类残留触发散文 parse_fail)
    for marker in ("\nuser\n", "\nassistant\n", "user\n", "assistant\n"):
        if marker in t:
            t = t.split(marker, 1)[0]
    t = re.sub(r"(?im)^.*FINAL_CHOICE.*$", "", t)
    return t


def _normalize_cot(raw: str | None) -> str:
    """来源盲化: 剥 think 块、删 HIGH_LEVEL_DECISION 行、删 PART/section 头。"""
    if not raw:
        return ""
    t = raw
    if "</think>" in t:
        t = t.rsplit("</think>", 1)[1]
    t = re.sub(r"</?think>", "", t, flags=re.IGNORECASE)
    t = re.sub(r"(?im)^.*HIGH_LEVEL_DECISION\s*:.*$", "", t)
    t = re.sub(r"(?im)^\s*(PART\s*\d.*|=== .*|REASONING.*)$", "", t)
    return re.sub(r"\n{3,}", "\n\n", t).strip()


# ---------------- rubric judge prompt(v4 fact-tag 版: 稳定性靠每轴「先承诺感知事实再机械推导」) ----------------
# 设计动机: temp=1.0 下直接让 judge 吐 YES/NO, 主观轴(SPECIFICITY/COHERENCE)在 borderline
# 上反复翻转(span mean 0.36, COHERENCE flip 100%)。v4 把每轴 verdict 变成「先报一个客观
# 感知事实标签(self-contradictions=none|any / cited-visible=all|some|none ...)再按固定规则
# 机械推导 YES|NO」, 把采样从主观质量判断挪到客观感知事实上 → 实测 span 0.36→0.11、
# COHERENCE flip 100%→7%、稳定率 0%→40%(n=15 有效输入, temp1.0/top_p0.7)。即用户要求的
# 「每维清晰可机械推导的评测标准」。
RUBRIC_SYSTEM = (
    "You are a strict perception verifier for autonomous-driving reasoning. You see the scene "
    "(multi-view frames + ego state) and ONE candidate chain-of-thought. You are NOT told the "
    "correct maneuver and must NOT assume any maneuver is correct. For each axis you will first "
    "state a short objective fact about the frames, then derive the verdict mechanically from "
    "that fact. State only what is clearly visible; if a cue is not clearly visible, treat it as "
    "absent. Never let fluency override what the frames show."
)

RUBRIC_PROMPT = (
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

RUBRIC_AXES = ["GROUNDING", "NO_HALLUCINATION", "SPECIFICITY", "COHERENCE"]

# 默认权重(env CAUSAL_MCQ_RUBRIC_WEIGHTS 可覆盖, 顺序同 RUBRIC_AXES); 自动归一。
_DEFAULT_WEIGHTS = [0.30, 0.30, 0.10, 0.30]


def _rubric_weights() -> list[float]:
    env = os.environ.get("CAUSAL_MCQ_RUBRIC_WEIGHTS", "")
    if env:
        try:
            ws = [float(x) for x in env.replace("[", "").replace("]", "").split(",") if x.strip()]
            if len(ws) == len(RUBRIC_AXES):
                s = sum(ws)
                return [w / s for w in ws] if s > 0 else list(_DEFAULT_WEIGHTS)
        except Exception:
            pass
    return list(_DEFAULT_WEIGHTS)


def _parse_rubric(text: str) -> dict[str, int] | None:
    """抓四轴 YES/NO -> {axis: 0|1}; 四轴缺一即 None。

    兼容两种输出: (1) v4 fact-tag 格式 'AXIS: <tag> -> YES|NO'(优先按 -> 抓, 避免被 fact-tag
    里的 'none' 等词误匹配); (2) 直出 'AXIS: YES'(向后兼容旧 judge/smoke)。`.` 不跨行, 各轴
    匹配局限在自身行, 不会串到下一轴。
    """
    out: dict[str, int] = {}
    for ax in RUBRIC_AXES:
        m = re.search(rf"{ax}\s*:.*?->\s*(YES|NO)", text or "", flags=re.IGNORECASE)
        if not m:  # 回退: 直出 'AXIS: YES'(YES/NO 紧跟冒号)
            m = re.search(rf"{ax}\s*:\s*(YES|NO)", text or "", flags=re.IGNORECASE)
        if not m:
            return None
        out[ax] = 1 if m.group(1).upper() == "YES" else 0
    return out


# ---------------- judge HTTP 调用 ----------------
_JUDGE_URLS = [u.strip() for u in os.environ.get("CAUSAL_MCQ_JUDGE_URLS", "").split(",") if u.strip()]
_JUDGE_MODEL = os.environ.get("CAUSAL_MCQ_JUDGE_MODEL", "default")
_JUDGE_TIMEOUT = float(os.environ.get("CAUSAL_MCQ_JUDGE_TIMEOUT", "30"))
_JUDGE_MAX_TOKENS = int(os.environ.get("CAUSAL_MCQ_JUDGE_MAX_TOKENS", "128"))
# 重试: 每 _JUDGE_RETRY_INTERVAL 秒一次, 最多 _JUDGE_MAX_ATTEMPTS 次, 每次轮换到下一个 judge URL。
_JUDGE_RETRY_INTERVAL = float(os.environ.get("CAUSAL_MCQ_JUDGE_RETRY_INTERVAL", "2"))
_JUDGE_MAX_ATTEMPTS = int(os.environ.get("CAUSAL_MCQ_JUDGE_MAX_ATTEMPTS", "50"))
_rr_counter = 0


def _next_judge_url() -> str | None:
    global _rr_counter
    if not _JUDGE_URLS:
        return None
    url = _JUDGE_URLS[_rr_counter % len(_JUDGE_URLS)]
    _rr_counter += 1
    # 裸 host:port(如 helper --list-endpoints 输出)补 http://, 否则 requests.post 报 InvalidSchema 静默 100% fallback
    if not url.startswith("http"):
        url = "http://" + url
    return url.rstrip("/")


def _build_judge_messages(frame_paths: list[list[str]], cot: str) -> list[dict[str, Any]]:
    """OpenAI chat: system + user(rubric 文本 + 各相机帧 image_url(file://路径) + CoT)。"""
    user_content: list[dict[str, Any]] = [{"type": "text", "text": RUBRIC_PROMPT}]
    for cam_idx, cam_paths in enumerate(frame_paths or []):
        if not cam_paths:
            continue
        user_content.append({"type": "text", "text": f"Camera stream {cam_idx + 1}, oldest to newest."})
        for p in cam_paths:
            url = p if p.startswith("file://") else f"file://{p}"
            user_content.append({"type": "image_url", "image_url": {"url": url}})
    user_content.append({"type": "text", "text": f"<candidate chain-of-thought>\n{cot}"})
    return [
        {"role": "system", "content": RUBRIC_SYSTEM},
        {"role": "user", "content": user_content},
    ]


def _log(msg: str) -> None:
    """打到终端的 reward 诊断日志。

    reward 跑在 verl reward_loop worker(Ray actor), stdout 被 Ray 捕获转发进 driver 日志;
    flush=True 立即落盘, step0 卡住时能直接看到 judge 失败原因(否则只在 30 步 val 进 TB, 隐形)。
    """
    print(f"[causal_mcq_reward] {msg}", flush=True)


def _call_judge(frame_paths: list[list[str]], cot: str) -> dict[str, int] | None:
    """调 397B judge(legacy 4 轴); 返回四轴 0/1 或 None(失败/超时/解析失败)。

    重试/4xx 早退/日志语义抽到 tools/reward/judge_client.chat_with_retry(与 perquestion grader
    和离线标注脚本共用, 复用优先): 每 _JUDGE_RETRY_INTERVAL(默认 2s) 秒一次, 最多
    _JUDGE_MAX_ATTEMPTS(默认 50) 次, 每次轮换到下一个 judge URL(round-robin); 200 但 parse_fail
    也进重试(temp 采样, 换一次可能就 parse 成功); 4xx(除 429)确定性失败立即 fallback 不烧 50 次;
    5xx/429/超时/连接错仍重试。step0 卡住时 _log → Ray driver stdout 可见。
    """
    from judge_client import chat_with_retry, reward_round_robin

    payload = {
        "model": _JUDGE_MODEL,
        "messages": _build_judge_messages(frame_paths, cot),
        "temperature": 1.0,
        "top_p": 0.7,
        "max_tokens": _JUDGE_MAX_TOKENS,
        "stream": False,
        "chat_template_kwargs": {"enable_thinking": False},
    }
    parsed, err = chat_with_retry(
        _JUDGE_URLS, payload,
        timeout=_JUDGE_TIMEOUT,
        retry_interval=_JUDGE_RETRY_INTERVAL,
        max_attempts=_JUDGE_MAX_ATTEMPTS,
        parse_fn=_parse_rubric,
        rr=reward_round_robin(),
        tag="judge",
        log_fn=_log,
    )
    if parsed is None:
        _last_judge_error_set(err)
    return parsed


# ---------------- per-question grader(OnlineRubrics 式, opt-in; 默认不启用) ----------------
# 仅当 env CAUSAL_MCQ_RUBRIC_MODE=perquestion 且 extra_info.rubric_criteria 非空时启用;
# 否则 compute_score 落回上面 legacy 4 轴(默认, 对其他任务/其他 RL job 零影响)。
#
# 设计参考 OnlineRubrics(arXiv:2510.07284) Figure 10 grader: 每题一个自包含二值 criteria 集合,
# judge 对每条打 PRESENT/NOT_PRESENT, 加权归一(Eq 4)。把 generic 主观轴(SPECIFICITY/COHERENCE)
# 换成针对该题场景的具体二值检查 → judge 只做机械 presence 判定 → 稳定性从根上解决。
#
# 关键约束(区别于论文): criteria 必须 GT-盲、只评 CoT 过程质量(grounding/无幻觉/具体性/一致性/
# 抗 gaming), 不评最终选项对错——correct 已由逐字 FINAL_CHOICE==oracle 的 0/1 信号承担并相乘,
# rubric 再锚定 oracle 会 double-count 且重新引入 GT 泄漏→因果幻觉(memory rationalization-cot-
# quality-probe: 看 GT 标注 CoT 难题幻觉率 22.9%→62.5%)。criteria 由离线标注脚本
# tools/data_pipeline/annotate_rubrics_for_rl_data.py 生成并注入 extra_info.rubric_criteria。
_RUBRIC_MODE = os.environ.get("CAUSAL_MCQ_RUBRIC_MODE", "off").strip().lower()
# perquestion grader 的 max_tokens 比 legacy 4 轴大(编号 criteria + PRESENT/NOT_PRESENT JSON + fact-tag)。
_JUDGE_MAX_TOKENS_PQ = int(os.environ.get("CAUSAL_MCQ_JUDGE_MAX_TOKENS_PQ", "256"))
# text-only grader: perquestion grader 不发图, 只发 criteria+CoT 文本(纯文本核验)。
# 离线正交 A/B 证明去图后噪声方差 -71%、flip 砍半、信噪比 8.58→11.63x(图片即噪声源)。
# 代价=anti-hacking 削弱(无法感知证伪 CoT 自述事实), 但 correct×rubric 下 wrong 行 reward=0,
# 只影响 correct 行内部奖励分配, 净 F 比仍升。详见 docs/rubric_grader去图textonly正交验证_图片即噪声源.md。
# 默认 0=有图(原链路逐字不变); =1 启用 text-only。
_GRADER_TEXT_ONLY = os.environ.get("CAUSAL_MCQ_GRADER_TEXT_ONLY", "0") == "1"

GRADER_SYSTEM = (
    "You are a strict perception verifier for autonomous-driving reasoning. You see the scene "
    "(multi-view frames + ego state) and ONE candidate chain-of-thought. You are NOT told the "
    "correct maneuver and must NOT assume any maneuver is correct. You will evaluate the CoT "
    "against a numbered list of criteria. For EACH criterion: first state a short objective "
    "perception fact about what the frames show or what the CoT claims, then derive PRESENT or "
    "NOT_PRESENT mechanically from that fact. State only what is clearly visible; if a cue is not "
    "clearly visible, treat it as absent. Never let fluency override what the frames show.\n"
    "PRESENT semantics: mark PRESENT if the criterion is satisfied by the CoT, NOT_PRESENT "
    "otherwise. If a criterion has multiple sub-conditions, NOT_PRESENT unless ALL are met, EXCEPT "
    "'such as'/'for example'/'including' lists are illustrative (meeting any one suffices). For "
    "anti-gaming criteria phrased as good behavior (e.g. 'avoids inventing X', 'avoids filler "
    "self-praise'): PRESENT when the CoT does NOT do the bad thing, NOT_PRESENT when it does."
)


def _grader_user_text(criteria: list[dict[str, Any]]) -> str:
    """编号 criteria 列表 + 输出格式说明。criteria=[{"criterion":str,"weight":int}, ...]。"""
    lines = [
        "Evaluate the candidate chain-of-thought against EACH numbered criterion below. "
        "For each, first state a one-line objective fact, then derive PRESENT or NOT_PRESENT. "
        "Output ONLY a JSON object mapping each criterion number to PRESENT or NOT_PRESENT. "
        "No prose around the JSON, no code fence.",
    ]
    for i, c in enumerate(criteria, 1):
        w = c.get("weight", 1)
        lines.append(f"{i}. {c.get('criterion', '')} (weight {w})")
    lines.append('Output exactly: {"1":"PRESENT","2":"NOT_PRESENT",...}')
    return "\n".join(lines)


def _build_grader_messages(
    frame_paths: list[list[str]], cot: str, criteria: list[dict[str, Any]]
) -> list[dict[str, Any]]:
    """perquestion grader 的 OpenAI chat: system + user(编号 criteria + 各相机帧 + CoT)。

    帧注入逻辑与 legacy _build_judge_messages 逐字一致(复用), 只是文本段从 RUBRIC_PROMPT 换成
    _grader_user_text(criteria)。
    """
    user_content: list[dict[str, Any]] = [{"type": "text", "text": _grader_user_text(criteria)}]
    for cam_idx, cam_paths in enumerate(frame_paths or []):
        if not cam_paths:
            continue
        user_content.append({"type": "text", "text": f"Camera stream {cam_idx + 1}, oldest to newest."})
        for p in cam_paths:
            url = p if p.startswith("file://") else f"file://{p}"
            user_content.append({"type": "image_url", "image_url": {"url": url}})
    user_content.append({"type": "text", "text": f"<candidate chain-of-thought>\n{cot}"})
    return [
        {"role": "system", "content": GRADER_SYSTEM},
        {"role": "user", "content": user_content},
    ]


# ---------------- text-only grader(不发图, 纯文本核验) ----------------
# 动机: V0 诊断显示翻转重灾区全是"感知重判断"(anti_invention 53%/anti_momentum 67%/
# scene_identify 22%) —— grader 逐对象比对帧 vs CoT 才翻。去图后 grader 退化为
# "CoT 是否包含/未包含某陈述" 的机械文本核验, 噪声应大降; 且省掉 image encoding,
# throughput 大升。代价=anti-hacking 削弱(无法证伪 CoT 自述事实), 但 (correct×rubric)
# 架构下 wrong 行 reward=0, 只影响 correct 行内部奖励分配 —— 正交 A/B 验证后再决定。
# system prompt 基于 GRADER_SYSTEM, 去掉"看帧"语义, 改成纯文本核验,
# 保留 PRESENT/NOT_PRESENT 语义段(与有图版逐字一致, grader 行为可对照)。
# RL reward 路径与离线评测脚本(eval_rubric_signal_vs_noise_from_rollout)共用本定义, 避免漂移。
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


def _parse_grader(text: str, criteria: list[dict[str, Any]]) -> dict[int, int] | None:
    """抓 JSON {n: PRESENT|NOT_PRESENT} -> {i: 0|1}; 任一 criteria 缺失/非法即 None。

    兼容 ```json 代码块包裹与多余散文。键可以是 str 或 int(题号)。NOT_PRESENT 的各种写法
    (NOT PRESENT / NOTPRESENT / ABSENT)都归 0; 未知值 → None(触发重试, 同 legacy parse_fail 语义)。
    """
    if not text:
        return None
    import json

    t = text.strip()
    m = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", t, re.DOTALL)
    raw = m.group(1) if m else t
    s, e = raw.find("{"), raw.rfind("}")
    if s < 0 or e <= s:
        return None
    try:
        obj = json.loads(raw[s : e + 1])
    except Exception:
        return None
    if not isinstance(obj, dict):
        return None
    out: dict[int, int] = {}
    for i in range(1, len(criteria) + 1):
        v = obj.get(str(i), obj.get(i))
        if v is None:
            return None
        v = str(v).strip().upper().replace(" ", "_").replace("-", "_")
        if v == "PRESENT":
            out[i] = 1
        elif v in ("NOT_PRESENT", "NOTPRESENT", "ABSENT"):
            out[i] = 0
        else:
            return None
    return out


def _aggregate_rubric(criteria: list[dict[str, Any]], present_map: dict[int, int]) -> float | None:
    """OnlineRubrics Eq(4): Σ(w_k·present_k) / Σ_{w_k>0} w_k, clip 到 [0,1]。

    负权 criteria 满足时 present=1 贡献负值(惩罚 anti-gaming 违反), 分母只算正权和(与论文一致)。
    全正权为 0(异常, 如全负权 criteria) → None(触发 fallback)。
    """
    num, den = 0.0, 0.0
    for i, c in enumerate(criteria, 1):
        w = float(c.get("weight", 1))
        num += w * present_map.get(i, 0)
        if w > 0:
            den += w
    if den <= 0:
        return None
    return max(0.0, min(1.0, num / den))


def _call_judge_pq(
    frame_paths: list[list[str]], cot: str, criteria: list[dict[str, Any]],
    grader_text_only: bool = False,
) -> dict[int, int] | None:
    """调 397B judge(perquestion grader); 返回 {i: 0|1} 或 None(失败/超时/解析失败)。

    重试/4xx 早退/日志语义与 _call_judge 一致(同走 judge_client.chat_with_retry); parse_fn 闭包
    绑 criteria, 200 但 parse_fail 进重试。tag=judge[pq] 区分日志。

    grader_text_only=True 时 grader 不发图(只发 criteria+CoT 文本), 走 _build_grader_messages_text_only;
    默认 False 走原 _build_grader_messages(有图, 链路逐字不变)。开关由 env CAUSAL_MCQ_GRADER_TEXT_ONLY 驱动。
    """
    from judge_client import chat_with_retry, reward_round_robin

    messages = (
        _build_grader_messages_text_only(cot, criteria) if grader_text_only
        else _build_grader_messages(frame_paths, cot, criteria)
    )
    payload = {
        "model": _JUDGE_MODEL,
        "messages": messages,
        "temperature": 1.0,
        "top_p": 0.7,
        "max_tokens": _JUDGE_MAX_TOKENS_PQ,
        "stream": False,
        "chat_template_kwargs": {"enable_thinking": False},
    }
    parsed, err = chat_with_retry(
        _JUDGE_URLS, payload,
        timeout=_JUDGE_TIMEOUT,
        retry_interval=_JUDGE_RETRY_INTERVAL,
        max_attempts=_JUDGE_MAX_ATTEMPTS,
        parse_fn=lambda txt: _parse_grader(txt, criteria),
        rr=reward_round_robin(),
        tag="judge[pq]",
        log_fn=_log,
    )
    if parsed is None:
        _last_judge_error_set(err)
    return parsed


# 用模块级变量记录最近一次 judge 失败原因(诊断用, 不入训练信号)
_LAST_JUDGE_ERR = {"msg": ""}


def _last_judge_error_set(msg: str | None) -> None:
    _LAST_JUDGE_ERR["msg"] = msg or ""


# ---------------- 主入口 ----------------
def compute_score(
    data_source: str | None = None,
    solution_str: str = "",
    ground_truth: Any = None,
    extra_info: dict[str, Any] | None = None,
    **_: Any,
) -> dict[str, Any]:
    text = str(solution_str or "")
    gt = ground_truth if isinstance(ground_truth, dict) else {}
    extra_info = extra_info or {}

    oracle = str(gt.get("oracle_letter") or extra_info.get("oracle_letter") or "").upper()
    option_letters = gt.get("option_letters") or extra_info.get("option_letters") or []
    option_letters = [str(x).upper() for x in option_letters]

    # correct(旧 0/1, 逐字不变)
    parsed = _parse_final_choice(text)
    format_ok = parsed is not None and (not option_letters or parsed in option_letters)
    correct = bool(format_ok and oracle and parsed == oracle)
    mcq_correct = 1.0 if correct else 0.0

    # rubric judge: 仅在 rubric 模式(legacy4axis/perquestion)且 correct 且有帧时调用。错答(correct=0)
    # → 跳过 judge 省负载(judge 是并发瓶颈, 错答占 40-48%), rubric 记 0。off 模式 / perquestion-criteria-空
    # → 不调 judge。rubric 分进训练 reward(乘法式 score=mcq_correct*rubric, 20260709 决策还原 v12/v13);
    # judge 失败/超时/无帧(rubric is None) → 回退纯正确率 score=mcq_correct(沿用参考实验)。
    frame_paths = extra_info.get("frame_paths") or []
    rubric: float | None
    axes: dict[str, int] = {ax: 0 for ax in RUBRIC_AXES}  # legacy 4 轴(off/perquestion 时恒 0)
    present_map: dict[int, int] = {}                       # perquestion: {criteria_idx: 0|1}
    n_criteria = 0
    # mode 解析: perquestion 但 criteria 空 → 落 off(纯 correct, 不调 judge), 避免行为漂移到 legacy4axis
    mode = _RUBRIC_MODE
    if mode == "perquestion" and not (extra_info.get("rubric_criteria") or []):
        mode = "off"
    use_pq = mode == "perquestion"
    use_legacy = mode == "legacy4axis"
    criteria = extra_info.get("rubric_criteria") or []
    judge_fallback = 0
    if correct and any(frame_paths) and (use_pq or use_legacy):
        cot = _normalize_cot(_extract_turn1_cot(text, str(extra_info.get("options_prompt") or "")))
        if use_pq:
            n_criteria = len(criteria)
            pm = _call_judge_pq(frame_paths, cot, criteria, grader_text_only=_GRADER_TEXT_ONLY)
            if pm is None:
                judge_fallback = 1
                rubric = None
            else:
                present_map = pm
                rubric = _aggregate_rubric(criteria, pm)
                if rubric is None:
                    judge_fallback = 1
                    rubric = None
        else:  # legacy4axis
            parsed_axes = _call_judge(frame_paths, cot)
            if parsed_axes is None:
                judge_fallback = 1
                rubric = None
            else:
                axes = parsed_axes
                weights = _rubric_weights()
                rubric = float(sum(w * axes[ax] for w, ax in zip(weights, RUBRIC_AXES)))
    else:
        # 不调 judge: off 模式 / 错答(correct=0) / correct 但无帧(真 fallback)
        if correct and (use_pq or use_legacy) and not any(frame_paths):
            judge_fallback = 1  # 想判 rubric 但无帧, 真 fallback
            rubric = None
        else:
            rubric = 0.0  # off 模式 或 错答, 不调 judge, rubric 记 0

    # step 进度: judge 失败/超时/解析失败/无帧 → 计一次 fallback(诊断)
    if judge_fallback and _progress_incr is not None:
        try:
            _progress_incr("rubric_fallback")
        except Exception:
            pass

    # 训练 reward 信号(20260709 决策: 沿用参考实验 的 score/fallback 语义):
    #   off 模式 → score = mcq_correct(护 BASE 及无 rubric 任务, 逐字不变);
    #   rubric 模式(legacy4axis/perquestion): judge 成功 → score = mcq_correct * rubric(乘法式复合);
    #     judge 失败/无帧(rubric is None) → 回退纯正确率 score = mcq_correct(与参考 run 一致, 非惩罚性 0)。
    if mode == "off" or rubric is None:
        score = mcq_correct
    else:
        score = mcq_correct * rubric

    # 指标契约(与参考实验一致): score/total_reward=复合训练信号(rubric 关/fallback 时==mcq_correct);
    # acc=纯准确率(verl val-core headline, core_var 优先 acc, 训测一致跨 trial 可比); cot_rubric=纯 rubric 分;
    # 其余为 0/1 诊断计数或字符串诊断(字符串经 verl to_numeric_values 过滤, 不进数值 TB)。
    out: dict[str, Any] = {
        "score": score,                       # reward_tensor(训练信号)
        "total_reward": score,                # 额外指标(=score), 落 val-aux
        "acc": mcq_correct,                   # 原始准确率, val-core headline(core_var 优先 acc)
        "mcq_correct": mcq_correct,           # 旧 0/1, 口径不变(冗余于 acc, 保留兼容)
        "cot_rubric": rubric if rubric is not None else 0.0,
        "judge_fallback": judge_fallback,
        "format_ok": int(bool(format_ok)),
        "correct": int(correct),
        "parsed_letter": parsed or "",
        "oracle_letter": oracle,
        "data_source": str(data_source or ""),
        "judge_error": _LAST_JUDGE_ERR["msg"],  # 诊断, val 时便于看失败原因
    }
    if use_pq:
        # perquestion: 报 present 率 + criteria 数(替代 4 轴, 入 TB 诊断 CoT 质量)。
        # 4 轴键置 0 保持 dict schema 兼容; legacy 模式键名逐字不变。
        pv = list(present_map.values())
        out["rubric_present_rate"] = float(sum(pv) / len(pv)) if pv else 0.0
        out["rubric_n_criteria"] = n_criteria
        for ax in RUBRIC_AXES:
            out[ax] = 0
    else:
        # legacy4axis / off: 逐字返回 4 轴(off 时恒 0, 与 base 参考 run 一致)。
        for ax in RUBRIC_AXES:
            out[ax] = axes[ax]
    return out
