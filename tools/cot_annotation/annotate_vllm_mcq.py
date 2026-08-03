#!/usr/bin/env python3
"""Phase 3: blind multiple-choice CoT annotation with a vLLM teacher (e.g. Qwen3.5-397B-A17B).

Reads MCQ JSONL produced by ``build_traj_mcq.py`` (each record has an ``mcq`` block with
shuffled candidate trajectories and a hidden oracle slot), shows the teacher the scene
frames + ego state + candidate trajectories, and asks it to pick one option WITHOUT seeing
the GT. Records the teacher's chosen option, the mapped token id, and the full CoT.

Heavy reuse of the existing annotator's media decoding and vLLM client (no re-impl, no edits
to existing files). Scales via process-level sharding (--num-shards/--shard-index) so many
clients can hit one server in parallel; each shard is independently resumable (--resume).
"""

from __future__ import annotations

import argparse
import json
import math
import os
import random
import re
import sys
import time
from pathlib import Path
from types import SimpleNamespace
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) in sys.path:
    sys.path = [p for p in sys.path if p != str(REPO_ROOT)]
sys.path.insert(0, str(REPO_ROOT))

# Reuse media decode + vLLM client + ego-state text from the legacy annotator.
from tools.cot_annotation.annotate_vllm_unified import (  # noqa: E402
    collect_camera_frames,
    image_to_data_uri,
    state_text,
    call_vllm,
    iter_jsonl,
)
from tools.cot_annotation.mcq_prompts import (  # noqa: E402
    COT_MODES,
    COT_STYLES,
    CAUSAL_ISOLATED_PLAN_VERSIONS,
    CAUSAL_ISOLATED_PLAN_LATEST,
    causal_isolated_plan_body,
    mcq_system_prompt,
    mcq_user_prompt,
    build_mcq_part1_prompt,
    build_mcq_part2_prompt,
)

PROMPT_VERSION = "traj_token_mcq_blind_choice_v1"


def shuffle_mcq_options(mcq: dict[str, Any], token: str, base_seed: int) -> tuple[dict[str, Any], list[int]]:
    """Return (shuffled_mcq, perm): a copy of the ``mcq`` block with the candidate options
    randomly permuted, plus the applied permutation (new position i shows old option ``perm[i]``).

    The permutation is keyed DETERMINISTICALLY by ``(base_seed, token, oracle_token_id)`` via a
    seeded ``random.Random`` — so it is identical across client shards, across ``--resume`` runs,
    and across the (token, oracle) collisions in 困难100 (100 rows / 98 tokens). The letters
    (A, B, C, ...) stay fixed in position; only the trajectory shown under each letter moves.
    ``candidates`` / ``option_token_ids`` and the ``oracle_*`` / ``cv_*`` index+letter fields are
    all reordered consistently; the token-id fields (``oracle_token_id`` / ``cv_token_id``) are
    INVARIANT, so the strict scorer (``chosen_token_id == oracle_token_id``) is unaffected — the
    shuffle only randomizes the POSITION of the correct option, removing any positional bias baked
    into the build-time order.
    """
    letters = list(mcq["option_letters"])
    n = len(letters)
    old_tokens = list(mcq["option_token_ids"])
    old_cands = list(mcq["candidates"])
    oracle = mcq.get("oracle_token_id")
    # str seed -> version-2 stable hashing, process-independent (unlike builtin hash()).
    rng = random.Random(f"{base_seed}|{token}|{oracle}")
    perm = list(range(n))
    rng.shuffle(perm)

    new_tokens = [old_tokens[perm[i]] for i in range(n)]
    new_cands: list[dict[str, Any]] = []
    for i in range(n):
        c = dict(old_cands[perm[i]])
        c["letter"] = letters[i]  # relabel to the position it now occupies
        new_cands.append(c)

    out = dict(mcq)
    out["option_token_ids"] = new_tokens
    out["candidates"] = new_cands
    if oracle is not None and oracle in new_tokens:
        oi = new_tokens.index(int(oracle))
        out["oracle_option_index"] = oi
        out["oracle_option_letter"] = letters[oi]
    cv = mcq.get("cv_token_id")
    if cv is not None and cv in new_tokens:
        ci = new_tokens.index(int(cv))
        out["cv_option_index"] = ci
        out["cv_option_letter"] = letters[ci]
    return out, perm


def _mean_token_entropy(choice: Any) -> tuple[float | None, int]:
    """Paper-definition token-level predictive entropy H(s_t|q) of one generated sequence.

    Uses the per-token top-K logprobs returned by vLLM (``choice.logprobs.content[t].top_logprobs``).
    vLLM/OpenAI logprobs are natural-log probabilities, so the (top-K truncated) Shannon entropy of
    position t is ``H_t = -Σ_{i∈topK} p_i·log p_i`` with ``p_i = exp(logprob_i)`` (NOT renormalized —
    a faithful truncated estimate of the full-vocab entropy that is tight for peaky next-token
    distributions). Returns (mean over tokens in nats, num_tokens). (None, 0) if no logprobs.
    """
    lp = getattr(choice, "logprobs", None)
    content = getattr(lp, "content", None) if lp is not None else None
    if not content:
        return None, 0
    Hs: list[float] = []
    for tok in content:
        tops = getattr(tok, "top_logprobs", None) or []
        if not tops:
            continue
        H = 0.0
        for t in tops:
            p = math.exp(t.logprob)
            if p > 0.0:
                H -= p * t.logprob  # -p*log(p), logprob is ln(p)
        Hs.append(H)
    if not Hs:
        return None, 0
    return sum(Hs) / len(Hs), len(Hs)


def call_vllm_n(client: Any, margs: SimpleNamespace, messages: list[dict[str, Any]], n: int) -> list[dict[str, Any]]:
    """Sample ``n`` independent completions for one prompt in a single request.

    Mirrors the reused ``call_vllm`` (same model/temperature/max_tokens/retry shape) but asks
    vLLM for ``n`` choices at once so the shared (image-heavy) prefill is computed only once.
    Returns a list of ``n`` dicts ``{"text", "entropy", "ntok"}``; ``entropy``/``ntok`` are
    populated only when ``margs.logprobs`` is set (else None/0). Falls back to fewer if the
    server returns fewer choices.
    """
    want_lp = bool(getattr(margs, "logprobs", False))
    if n <= 1:
        return [_single_with_lp(client, margs, messages)] if want_lp else [{"text": call_vllm(client, margs, messages), "entropy": None, "ntok": 0}]
    extra_body: dict[str, Any] = {}
    if getattr(margs, "top_k", None) is not None:
        extra_body["top_k"] = margs.top_k
    if getattr(margs, "extra_body_extra", None):
        extra_body.update(margs.extra_body_extra)
    last_exc: Exception | None = None
    for attempt in range(margs.retries + 1):
        try:
            kwargs: dict[str, Any] = {
                "model": margs.model,
                "messages": messages,
                "temperature": margs.temperature,
                "top_p": margs.top_p,
                "max_tokens": margs.max_tokens,
                "n": n,
            }
            if want_lp:
                kwargs["logprobs"] = True
                kwargs["top_logprobs"] = int(getattr(margs, "top_logprobs", 20))
            if extra_body:
                kwargs["extra_body"] = extra_body
            response = client.chat.completions.create(**kwargs)
            outs: list[dict[str, Any]] = []
            for c in response.choices:
                ent, ntok = _mean_token_entropy(c) if want_lp else (None, 0)
                outs.append({"text": c.message.content or "", "entropy": ent, "ntok": ntok})
            return outs
        except Exception as exc:  # noqa: BLE001 - reuse legacy retry semantics
            last_exc = exc
            if attempt < margs.retries:
                time.sleep(margs.retry_sleep * (attempt + 1))
    raise RuntimeError(f"vLLM n-sample request failed after {margs.retries + 1} attempts: {last_exc}")


def _single_with_lp(client: Any, margs: SimpleNamespace, messages: list[dict[str, Any]]) -> dict[str, Any]:
    """Single completion WITH logprobs (used for non-batch sampling / chunk top-up)."""
    extra_body: dict[str, Any] = {}
    if getattr(margs, "top_k", None) is not None:
        extra_body["top_k"] = margs.top_k
    if getattr(margs, "extra_body_extra", None):
        extra_body.update(margs.extra_body_extra)
    last_exc: Exception | None = None
    for attempt in range(margs.retries + 1):
        try:
            kwargs: dict[str, Any] = {
                "model": margs.model, "messages": messages, "temperature": margs.temperature,
                "top_p": margs.top_p, "max_tokens": margs.max_tokens,
                "logprobs": True, "top_logprobs": int(getattr(margs, "top_logprobs", 20)),
            }
            if extra_body:
                kwargs["extra_body"] = extra_body
            c = client.chat.completions.create(**kwargs).choices[0]
            ent, ntok = _mean_token_entropy(c)
            return {"text": c.message.content or "", "entropy": ent, "ntok": ntok}
        except Exception as exc:  # noqa: BLE001
            last_exc = exc
            if attempt < margs.retries:
                time.sleep(margs.retry_sleep * (attempt + 1))
    raise RuntimeError(f"vLLM single logprob request failed after {margs.retries + 1} attempts: {last_exc}")


def sample_part1(client: Any, margs: SimpleNamespace, messages: list[dict[str, Any]],
                 n: int, batch: bool, batch_size: int = 8) -> list[dict[str, Any]]:
    """Get ``n`` Part-1 plans as dicts ``{"text", "entropy", "ntok"}``.

    batch=True -> request in chunks of up to ``batch_size`` choices each (shares the image
    prefill within a chunk while bounding per-request cost/timeout, and isolating failures to
    one chunk instead of the whole question). batch=False -> n independent single calls.
    ``entropy``/``ntok`` are populated only when ``margs.logprobs`` is set.
    """
    want_lp = bool(getattr(margs, "logprobs", False))
    if not batch:
        if want_lp:
            return [_single_with_lp(client, margs, messages) for _ in range(n)]
        return [{"text": call_vllm(client, margs, messages), "entropy": None, "ntok": 0} for _ in range(n)]
    bs = max(1, int(batch_size))
    outs: list[dict[str, Any]] = []
    while len(outs) < n:
        want = min(bs, n - len(outs))
        chunk = call_vllm_n(client, margs, messages, want)
        # Top up within the chunk if the server returned fewer than requested (rare).
        while len(chunk) < want:
            chunk.append(_single_with_lp(client, margs, messages) if want_lp
                         else {"text": call_vllm(client, margs, messages), "entropy": None, "ntok": 0})
        outs.extend(chunk[:want])
    return outs[:n]


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Blind MCQ CoT annotation with a vLLM teacher.")
    p.add_argument("--input", required=True, help="MCQ JSONL from build_traj_mcq.py.")
    p.add_argument("--output-dir", required=True)
    p.add_argument("--base-url", default=None, help="OpenAI-compatible vLLM base URL.")
    p.add_argument("--model", default=None, help="Served model name in vLLM.")
    p.add_argument("--api-key", default=None)
    p.add_argument("--api-key-env", default=None)
    p.add_argument("--limit", type=int, default=None)
    p.add_argument("--num-shards", type=int, default=1)
    p.add_argument("--shard-index", type=int, default=0)
    p.add_argument("--resume", action="store_true", help="Skip tokens already present in the shard output.")
    p.add_argument("--frame-cache-dir", default=None)
    p.add_argument("--max-frames-per-camera", type=int, default=4)
    p.add_argument("--temperature", type=float, default=0.0)
    p.add_argument("--top-p", type=float, default=1.0)
    p.add_argument("--top-k", type=int, default=None)
    p.add_argument("--max-tokens", type=int, default=4096)
    p.add_argument("--request-timeout", type=float, default=180.0)
    p.add_argument("--retries", type=int, default=2)
    p.add_argument("--retry-sleep", type=float, default=2.0)
    p.add_argument("--frame-color-space", choices=["rgb", "bgr"], default="rgb")
    p.add_argument("--image-format", choices=["jpeg", "png"], default="jpeg")
    p.add_argument("--jpeg-quality", type=int, default=90)
    p.add_argument("--dry-run", action="store_true", help="Pick the first option without calling vLLM (wiring smoke).")
    p.add_argument("--num-samples", type=int, default=1,
                   help="每题独立采样次数(pass@k 用 >1，需 temperature>0 才有多样性)。每次写一行带 sample_index。")
    p.add_argument("--no-batch-samples", action="store_true",
                   help="不要用 vLLM n= 一次返回多采样(twoturn 的 Part-1)，改成循环逐次请求(服务不支持 n>1 时的回退)。")
    p.add_argument("--sample-batch-size", type=int, default=8,
                   help="批量采样时每次 vLLM 请求最多返回的 choices 数(分块，限单请求开销/超时风险)。")
    p.add_argument("--logprobs", action="store_true",
                   help="请求生成 token 的 top_logprobs，按论文定义算每样本 token 级预测熵 H(s_t|q)，"
                        "写入 gen_mean_entropy/gen_num_tokens(twoturn 模式算在 Part-1 主推理上)。")
    p.add_argument("--top-logprobs", type=int, default=20,
                   help="每个生成位置取的 top-K logprobs 数(算截断香农熵的 K)。")
    p.add_argument("--include-action-label", action="store_true",
                   help="把规则派生的动作标签也注入候选(默认只给 waypoint 轨迹，让 teacher 直接读几何)。")
    p.add_argument("--no-think", action="store_true",
                   help="关闭 teacher 的 thinking：透传 chat_template_kwargs={enable_thinking:false}，让模型直接出"
                        "正文(无 <think> 草稿)。用于 think vs no-think 公平对比(其余配置须保持一致)。")
    p.add_argument("--cot-style", choices=COT_STYLES, default="autovla",
                   help="CoT prompt 风格：autovla(默认,场景/agent/风险/route 分解) 或 causal(显式因果链)。")
    p.add_argument("--cot-mode", choices=COT_MODES, default="direct",
                   help="推理模式(与 --cot-style 正交)：direct(默认,看着选项直接选) 或 "
                        "isolated(选项隔离：先做选项无关推理+HIGH_LEVEL_DECISION,再匹配选项)。")
    p.add_argument("--prompt-version", type=int, default=None,
                   help="仅对 --cot-style causal --cot-mode isolated 生效：选用 "
                        "CAUSAL_ISOLATED_PLAN_VERSIONS 里的第 N 版 Part-1 因果引导(默认=最新版)。")
    p.add_argument("--shuffle-options", dest="shuffle_options", action="store_true", default=True,
                   help="评测时随机打乱每题选项顺序(默认开启)。按 (seed,token,oracle) 做确定性置换，"
                        "shard/resume/重跑一致；letters 与 oracle_token_id 不变，仅随机化正确项的位置以消除位置偏置。")
    p.add_argument("--no-shuffle-options", dest="shuffle_options", action="store_false",
                   help="关闭选项打乱，沿用数据集 build 时的固定选项顺序。")
    p.add_argument("--shuffle-seed", type=int, default=20260629,
                   help="选项打乱的基础随机种子(与每题 token/oracle 组合成确定性置换；默认 20260629)。")
    return p.parse_args()


def _media_args(args: argparse.Namespace) -> SimpleNamespace:
    """A namespace shaped for the reused collect_camera_frames/call_vllm helpers."""
    return SimpleNamespace(
        max_frames_per_camera=args.max_frames_per_camera,
        frame_color_space=args.frame_color_space,
        image_format=args.image_format,
        jpeg_quality=args.jpeg_quality,
        model=args.model,
        temperature=args.temperature,
        top_p=args.top_p,
        top_k=args.top_k,
        max_tokens=args.max_tokens,
        retries=args.retries,
        retry_sleep=args.retry_sleep,
        logprobs=bool(getattr(args, "logprobs", False)),
        top_logprobs=int(getattr(args, "top_logprobs", 20)),
        # 关 think 时透传给 vLLM 的额外 extra_body；call_vllm / call_vllm_n 会 merge 进去。
        extra_body_extra=({"chat_template_kwargs": {"enable_thinking": False}}
                          if getattr(args, "no_think", False) else None),
    )


def _extract_json(text: str) -> dict[str, Any] | None:
    try:
        return json.loads(text)
    except Exception:
        pass
    # Strip ```json fences if present, then grab the first balanced object.
    stripped = re.sub(r"```(?:json)?", "", text)
    start = stripped.find("{")
    if start < 0:
        return None
    depth = 0
    for i in range(start, len(stripped)):
        c = stripped[i]
        if c == "{":
            depth += 1
        elif c == "}":
            depth -= 1
            if depth == 0:
                try:
                    return json.loads(stripped[start : i + 1])
                except Exception:
                    return None
    return None


def parse_choice(raw_text: str, valid_letters: list[str]) -> tuple[str | None, dict[str, Any] | None]:
    """Return (chosen_letter, parsed_cot_dict). chosen_letter is None if unparseable/invalid.

    The teacher is a free-form reasoning model, so the primary signal is the trailing
    ``FINAL_CHOICE: X`` line. JSON / "Option X" / "Answer: X" are kept as fallbacks.
    """
    valid = set(valid_letters)
    letter = None
    # Primary: the explicit final-choice line (take the LAST match in case it reasons aloud).
    finals = re.findall(r"FINAL[_\s]*CHOICE\W+([A-Z])", raw_text, flags=re.IGNORECASE)
    for cand in reversed(finals):
        if cand.upper() in valid:
            letter = cand.upper()
            break
    obj = _extract_json(raw_text)
    if letter is None and obj and isinstance(obj.get("chosen_option"), str):
        m = re.search(r"[A-Z]", obj["chosen_option"].upper())
        if m and m.group(0) in valid:
            letter = m.group(0)
    if letter is None:
        # Last-resort free-text patterns; take the last occurrence.
        for pat in (r"chosen[_\s]*option\W+([A-Z])", r"\banswer\W+([A-Z])\b", r"\boption\s+([A-Z])\b"):
            ms = re.findall(pat, raw_text, flags=re.IGNORECASE)
            if ms and ms[-1].upper() in valid:
                letter = ms[-1].upper()
                break
    return letter, obj


def main() -> None:
    args = parse_args()
    if not (0 <= args.shard_index < args.num_shards):
        raise ValueError("--shard-index must be in [0, --num-shards)")

    # Resolve the causal-isolated prompt version actually in effect (meaningful for the
    # option-blind plan modes: isolated (single-call) and twoturn (two-call). Recorded on
    # every row for provenance/regression comparison).
    causal_isolated = (args.cot_style == "causal" and args.cot_mode in ("isolated", "twoturn"))
    active_prompt_version = (
        (CAUSAL_ISOLATED_PLAN_LATEST if args.prompt_version is None else int(args.prompt_version))
        if causal_isolated else None
    )
    if active_prompt_version is not None and active_prompt_version not in CAUSAL_ISOLATED_PLAN_VERSIONS:
        raise ValueError(
            f"--prompt-version {active_prompt_version} unknown; "
            f"available: {sorted(CAUSAL_ISOLATED_PLAN_VERSIONS)}"
        )

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    shard_tag = f"shard{args.shard_index:03d}of{args.num_shards:03d}"
    annotated_path = output_dir / f"annotated_mcq_{shard_tag}.jsonl"
    errors_path = output_dir / f"errors_{shard_tag}.jsonl"
    frame_cache_dir = Path(args.frame_cache_dir) if args.frame_cache_dir else output_dir / "frame_cache"
    margs = _media_args(args)

    done_keys: set[tuple[str, int]] = set()
    if args.resume and annotated_path.exists():
        for _, rec in iter_jsonl(annotated_path):
            ann = rec.get("mcq_annotation") or {}
            si = int(ann.get("sample_index", 0))
            done_keys.add((str(rec.get("token")), si))

    n_samples = max(1, int(args.num_samples))
    batch_samples = (not args.no_batch_samples) and n_samples > 1

    client = None
    if not args.dry_run:
        if not args.base_url or not args.model:
            raise ValueError("--base-url and --model are required unless --dry-run is set")
        from openai import OpenAI

        api_key = args.api_key or (os.environ.get(args.api_key_env) if args.api_key_env else None)
        client = OpenAI(api_key=api_key or "EMPTY", base_url=args.base_url, timeout=args.request_timeout)

    attempted = ok = skipped = 0
    failed_questions = 0
    no_choice = 0
    open_mode = "a" if (args.resume and annotated_path.exists()) else "w"
    with annotated_path.open(open_mode, encoding="utf-8") as out_f, errors_path.open("a", encoding="utf-8") as err_f:
        for line_idx, record in iter_jsonl(Path(args.input)):
            if line_idx % args.num_shards != args.shard_index:
                continue
            if args.limit is not None and attempted >= args.limit:
                break
            mcq = record.get("mcq")
            if not mcq:
                continue
            token = str(record.get("token") or record.get("id") or line_idx)
            # Optionally permute the options (default on). Deterministic per (seed, token, oracle)
            # so the SAME order is used across shards / resume / re-runs; record the perm below.
            shuffle_perm: list[int] | None = None
            if args.shuffle_options:
                mcq, shuffle_perm = shuffle_mcq_options(mcq, token, args.shuffle_seed)
            # Per-question resume: skip only the sample indices already on disk.
            pending = [s for s in range(n_samples) if (token, s) not in done_keys]
            if not pending:
                skipped += 1
                continue
            attempted += 1
            valid_letters = list(mcq["option_letters"])
            try:
                cameras = collect_camera_frames(record, frame_cache_dir, margs)
                content: list[dict[str, Any]] = []
                for idx, camera in enumerate(cameras):
                    content.append({"type": "text", "text": f"Camera stream {idx + 1}: {camera['label']}; oldest to newest."})
                    for path in camera["paths"]:
                        content.append({"type": "image_url", "image_url": {"url": image_to_data_uri(path)}})

                # Produce ``len(pending)`` independent samples for this question. Each sample is a
                # (part1, part2, raw_text) triple in twoturn mode, or a single raw_text otherwise.
                m = len(pending)
                samples: list[dict[str, Any]] = []  # {part1, part2, raw_text, entropy, ntok}
                if args.cot_mode == "twoturn":
                    # Turn 1: scene + ego only, NO candidates -> Part-1 plan ending in
                    # HIGH_LEVEL_DECISION. Sampling diverges from the plan up, so each of the
                    # m Part-1 plans gets its OWN Turn-2 -> truly independent pass@k samples.
                    t1_content = content + [{"type": "text", "text": build_mcq_part1_prompt(
                        state_text(record), mcq, args.cot_style, active_prompt_version)}]
                    t1_messages = [
                        {"role": "system", "content": mcq_system_prompt(args.cot_style, args.cot_mode)},
                        {"role": "user", "content": t1_content},
                    ]
                    part2_user = {"role": "user", "content": build_mcq_part2_prompt(
                        mcq, args.include_action_label, args.cot_style, active_prompt_version)}
                    if args.dry_run:
                        for s in range(m):
                            p1 = f"PART 1 dry-run sample {pending[s]}\nHIGH_LEVEL_DECISION: go straight"
                            p2 = json.dumps({"chosen_option": valid_letters[pending[s] % len(valid_letters)],
                                             "chosen_reason": "dry-run option"})
                            samples.append({"part1": p1, "part2": p2,
                                            "raw_text": f"{p1}\n\n=== PART 2 — OPTION MATCH ===\n{p2}",
                                            "entropy": None, "ntok": 0})
                    else:
                        # Diversity (entropy) is measured on the Part-1 main reasoning (where sampling
                        # diverges); Part-2 is a short deterministic option-match.
                        part1_outs = sample_part1(client, margs, t1_messages, m, batch_samples, args.sample_batch_size)
                        for o in part1_outs:
                            p1 = o["text"]
                            t2_messages = t1_messages + [{"role": "assistant", "content": p1}, part2_user]
                            p2 = call_vllm(client, margs, t2_messages)
                            samples.append({"part1": p1, "part2": p2,
                                            "raw_text": f"{p1}\n\n=== PART 2 — OPTION MATCH ===\n{p2}",
                                            "entropy": o.get("entropy"), "ntok": o.get("ntok", 0)})
                else:
                    user_content = content + [{"type": "text", "text": mcq_user_prompt(
                        args.cot_style, args.cot_mode, state_text(record), mcq, args.include_action_label, active_prompt_version)}]
                    messages = [{"role": "system", "content": mcq_system_prompt(args.cot_style, args.cot_mode)},
                                {"role": "user", "content": user_content}]
                    if args.dry_run:
                        for s in range(m):
                            raw = json.dumps({"chosen_option": valid_letters[pending[s] % len(valid_letters)],
                                              "chosen_reason": "dry-run option"})
                            samples.append({"part1": None, "part2": None, "raw_text": raw,
                                            "entropy": None, "ntok": 0})
                    else:
                        raws = sample_part1(client, margs, messages, m, batch_samples, args.sample_batch_size)
                        for o in raws:
                            samples.append({"part1": None, "part2": None, "raw_text": o["text"],
                                            "entropy": o.get("entropy"), "ntok": o.get("ntok", 0)})

                # Emit one row per sample (carrying its sample_index).
                for s_local, sample in enumerate(samples):
                    sample_index = pending[s_local]
                    parse_src = sample["part2"] if args.cot_mode == "twoturn" else sample["raw_text"]
                    letter, cot_obj = parse_choice(parse_src, valid_letters)
                    chosen_token_id = None
                    chosen_index = None
                    if letter is not None:
                        chosen_index = valid_letters.index(letter)
                        chosen_token_id = int(mcq["option_token_ids"][chosen_index])
                    else:
                        no_choice += 1

                    record_out = dict(record)
                    record_out["mcq"] = mcq  # the (possibly shuffled) options the model actually saw
                    record_out["sample_index"] = sample_index
                    record_out["mcq_annotation"] = {
                        "backend": "dry_run" if args.dry_run else "vllm_openai_compatible",
                        "model": args.model,
                        "prompt_version": PROMPT_VERSION,
                        "cot_style": args.cot_style,
                        "cot_mode": args.cot_mode,
                        "no_think": bool(args.no_think),
                        "causal_isolated_plan_version": active_prompt_version,
                        "shuffle_options": bool(args.shuffle_options),
                        "shuffle_seed": args.shuffle_seed if args.shuffle_options else None,
                        "shuffle_perm": shuffle_perm,
                        "sample_index": sample_index,
                        "num_samples": n_samples,
                        "temperature": args.temperature,
                        "gt_visible_to_annotator": False,
                        "oracle_visible_to_annotator": False,
                        "chosen_option_letter": letter,
                        "chosen_option_index": chosen_index,
                        "chosen_token_id": chosen_token_id,
                        "cot": cot_obj,
                        "raw_text": sample["raw_text"],
                        "part1_raw_text": sample["part1"],
                        "part2_raw_text": sample["part2"],
                        "gen_mean_entropy": sample.get("entropy"),
                        "gen_num_tokens": sample.get("ntok", 0),
                        "source_path": f"{args.input}:{line_idx}",
                    }
                    out_f.write(json.dumps(record_out, ensure_ascii=False) + "\n")
                    out_f.flush()
                    ok += 1
            except Exception as exc:
                failed_questions += 1
                err_f.write(
                    json.dumps(
                        {"token": token, "source_path": f"{args.input}:{line_idx}", "error_type": type(exc).__name__, "error": str(exc)},
                        ensure_ascii=False,
                    )
                    + "\n"
                )
                err_f.flush()

    summary = {
        "input": args.input,
        "output_dir": str(output_dir),
        "annotated": str(annotated_path),
        "errors": str(errors_path),
        "shard": {"index": args.shard_index, "num_shards": args.num_shards},
        "num_samples": n_samples,
        "batch_samples": batch_samples,
        "temperature": args.temperature,
        "attempted": attempted,
        "annotated_ok": ok,
        "resumed_skipped": skipped,
        "no_choice": no_choice,
        "failed": failed_questions,
        "dry_run": args.dry_run,
        "prompt_version": PROMPT_VERSION,
        "cot_style": args.cot_style,
        "cot_mode": args.cot_mode,
        "causal_isolated_plan_version": active_prompt_version,
        "shuffle_options": bool(args.shuffle_options),
        "shuffle_seed": args.shuffle_seed if args.shuffle_options else None,
        "causal_isolated_plan_body": (
            causal_isolated_plan_body(active_prompt_version) if active_prompt_version is not None else None
        ),
        "model": args.model,
    }
    (output_dir / f"annotate_mcq_summary_{shard_tag}.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps(summary, ensure_ascii=False, indent=2), flush=True)


if __name__ == "__main__":
    main()
