#!/usr/bin/env python3
"""用本地 397B vLLM teacher 对通用 QA(MMFineReason 重标)unified jsonl 标注 CoT。

输入: mmfinereason_to_vl_unified.py --reannotate 产出的"待标注 unified" jsonl,
每条 conversations[0] 是 human(含 <image> + question), conversations[1] 是空 gpt,
metadata.gt_answer 是干净 GT 答案(仅参考, 不做对错过滤)。

本脚本:
  - 按 GT 形态自动分流 prompt(Qwen 官方规范):
    * GT 为单字母 A-H → 选择题: "Please show your choice in the answer field with only
      the choice letter, e.g., {"answer": "C"}."
    * 其他 → 数学/开放: "Please reason step by step, and put your final answer within \\boxed{}."
  - teacher 输出**原文直接存 gpt turn**(不做任何标签包装);
  - GT 命中按对应格式解析(\boxed{...} 或 {"answer": ...});
  - shard / resume / summary 同构 annotate_vllm_unified;
  - 自包含(不 import 仓库任何模块), 只依赖系统 Python 的 openai + Pillow。

不过滤(用户定 通用 400 条只要格式有效); 仅统计 GT 命中供参考。
"""

from __future__ import annotations

import argparse
import base64
import json
import re
import time
from pathlib import Path
from typing import Any

PROMPT_VERSION = "general_qa_397b_qwen_official_v2"

_MCQ_SUFFIX = 'Please show your choice in the answer field with only the choice letter, e.g., {"answer": "C"}.'
_MATH_SUFFIX = "Please reason step by step, and put your final answer within \\boxed{}."

_SYSTEM = "You are a careful multimodal reasoning assistant. Look at the image and answer the question."

# 答案提取
_BOXED_RE = re.compile(r"\\boxed\{([^}]*)\}", re.DOTALL)
_JSON_ANS_RE = re.compile(r'"answer"\s*:\s*"([^"]*)"', re.IGNORECASE)


def strip_media(text: str) -> str:
    return text.replace("<image>", "").replace("<video>", "").strip()


def is_mcq(gt_answer: str | None) -> bool:
    """GT 为单字母 A-H → 选择题。"""
    return bool(gt_answer and re.fullmatch(r"[A-H]", str(gt_answer).strip()))


def build_user_prompt(record: dict[str, Any]) -> str:
    """在 question 末尾追加 Qwen 官方格式后缀。"""
    human = record["conversations"][0]["value"]
    question = strip_media(human)
    gt = record.get("metadata", {}).get("gt_answer")
    suffix = _MCQ_SUFFIX if is_mcq(gt) else _MATH_SUFFIX
    return f"{question}\n\n{suffix}"


def extract_final_answer(raw: str, gt_answer: str | None) -> str | None:
    """根据题型从 teacher 原文提取最终答案。"""
    if is_mcq(gt_answer):
        # 尝试 {"answer": "C"} 格式
        m = re.findall(_JSON_ANS_RE, raw)
        if m:
            return m[-1].strip()
        # 兜底: 原文末尾最后一行的单字母
        lines = [l.strip() for l in raw.strip().splitlines() if l.strip()]
        for line in reversed(lines):
            t = line.strip().rstrip(".")
            if re.fullmatch(r"[A-H]", t):
                return t
        return None
    else:
        # 数学: \boxed{...}
        m = re.findall(_BOXED_RE, raw)
        if m:
            return m[-1].strip()
        return None


def answer_hits_gt(raw: str, gt_answer: str | None) -> bool | None:
    """用格式提取的 final 与 GT 比较(大小写无关子串)。GT 缺失返回 None。"""
    if not gt_answer:
        return None
    gt = str(gt_answer).strip().lower()
    if not gt:
        return None
    final = extract_final_answer(raw, gt_answer)
    if final is None:
        return None
    return gt in final.lower() or final.lower() in gt


def image_to_data_uri(path: str) -> str:
    suffix = Path(path).suffix.lower().lstrip(".") or "jpeg"
    mime = "jpeg" if suffix in {"jpg", "jpeg"} else suffix
    with open(path, "rb") as f:
        payload = base64.b64encode(f.read()).decode("ascii")
    return f"data:image/{mime};base64,{payload}"


def append_jsonl(path: Path, data: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as f:
        f.write(json.dumps(data, ensure_ascii=False) + "\n")


def call_vllm(client: Any, args: argparse.Namespace, messages: list[dict[str, Any]]) -> str:
    extra_body = {}
    if getattr(args, "top_k", None) is not None:
        extra_body["top_k"] = args.top_k
    last_exc: Exception | None = None
    retries = getattr(args, "retries", 0)
    retry_sleep = getattr(args, "retry_sleep", 2.0)
    for attempt in range(retries + 1):
        try:
            kwargs = {
                "model": args.model,
                "messages": messages,
                "temperature": args.temperature,
                "top_p": args.top_p,
                "max_tokens": args.max_tokens,
            }
            if extra_body:
                kwargs["extra_body"] = extra_body
            response = client.chat.completions.create(**kwargs)
            return response.choices[0].message.content or ""
        except Exception as exc:
            last_exc = exc
            if attempt < retries:
                time.sleep(retry_sleep * (attempt + 1))
    raise RuntimeError(f"vLLM request failed after {retries + 1} attempts: {last_exc}")


def build_messages(record: dict[str, Any]) -> list[dict[str, Any]]:
    """单图 + 含格式后缀的 question。"""
    image_path = record["image"][0]["path"]
    data_uri = image_to_data_uri(image_path)
    user_text = build_user_prompt(record)
    return [
        {"role": "system", "content": _SYSTEM},
        {
            "role": "user",
            "content": [
                {"type": "image_url", "image_url": {"url": data_uri}},
                {"type": "text", "text": user_text},
            ],
        },
    ]


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--input", required=True, help="待标注 unified jsonl(--reannotate 产出)")
    p.add_argument("--output-dir", required=True)
    p.add_argument("--base-url", default="http://localhost:8035/v1",
                   help="OpenAI 兼容 vLLM base URL(本地 397B 默认 8035)")
    p.add_argument("--model", default="qwen35-397b-mcq-teacher", help="served model name")
    p.add_argument("--api-key", default="EMPTY")
    p.add_argument("--limit", type=int, default=None, help="只标前 N 条(smoke)")
    p.add_argument("--num-shards", type=int, default=1)
    p.add_argument("--shard-index", type=int, default=0)
    p.add_argument("--resume", action="store_true", help="跳过本分片已完成的 token")
    p.add_argument("--temperature", type=float, default=0.7)
    p.add_argument("--top-p", type=float, default=0.9)
    p.add_argument("--top-k", type=int, default=None)
    p.add_argument("--max-tokens", type=int, default=4096)
    p.add_argument("--request-timeout", type=float, default=300.0)
    p.add_argument("--retries", type=int, default=2)
    p.add_argument("--retry-sleep", type=float, default=2.0)
    p.add_argument("--dry-run", action="store_true",
                   help="不调 vLLM, gpt 填占位; 验证 IO/格式")
    return p.parse_args()


def iter_jsonl(path: Path):
    with path.open("r", encoding="utf-8") as f:
        for line_idx, line in enumerate(f):
            if line.strip():
                yield line_idx, json.loads(line)


def main() -> None:
    args = parse_args()
    if args.num_shards < 1 or not (0 <= args.shard_index < args.num_shards):
        raise ValueError(f"invalid shard num_shards={args.num_shards} shard_index={args.shard_index}")

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    sharded = args.num_shards > 1
    suffix = f"_shard{args.shard_index:03d}of{args.num_shards:03d}" if sharded else ""
    annotated_path = output_dir / f"annotated_general{suffix}.jsonl"
    errors_path = output_dir / f"errors_general{suffix}.jsonl"
    summary_path = output_dir / f"annotate_general_summary{suffix}.json"

    # resume: 收集本分片已完成 token
    done_tokens: set[str] = set()
    if args.resume and annotated_path.exists():
        for _, rec in iter_jsonl(annotated_path):
            tok = rec.get("token") or rec.get("id")
            if tok is not None:
                done_tokens.add(str(tok))

    client = None
    if not args.dry_run:
        from openai import OpenAI
        client = OpenAI(api_key=args.api_key or "EMPTY", base_url=args.base_url,
                        timeout=args.request_timeout)

    stats = {"attempted": 0, "annotated_ok": 0, "resumed_skipped": 0,
             "failed": 0, "gt_hit": 0, "gt_total": 0}
    write_mode = "a" if (args.resume and annotated_path.exists()) else "w"
    n_seen = 0
    with annotated_path.open(write_mode, encoding="utf-8") as out:
        for line_idx, record in iter_jsonl(Path(args.input)):
            if line_idx % args.num_shards != args.shard_index:
                continue
            if args.limit is not None and n_seen >= args.limit:
                break
            n_seen += 1
            tok = str(record.get("token") or record.get("id"))
            if tok in done_tokens:
                stats["resumed_skipped"] += 1
                continue
            stats["attempted"] += 1
            try:
                if args.dry_run:
                    raw = "dry-run placeholder answer"
                else:
                    messages = build_messages(record)
                    raw = call_vllm(client, args, messages)
            except Exception as exc:
                stats["failed"] += 1
                append_jsonl(errors_path, {"token": tok, "error": str(exc)[:500]})
                continue

            # 原文直存, 不包装
            gt = record.get("metadata", {}).get("gt_answer")
            hit = answer_hits_gt(raw, gt)
            if hit is not None:
                stats["gt_total"] += 1
                if hit:
                    stats["gt_hit"] += 1

            record["conversations"][1]["value"] = raw
            md = record.setdefault("metadata", {})
            md["annotator"] = args.model
            md["annotate_prompt_version"] = PROMPT_VERSION
            md["mcq"] = is_mcq(gt)
            md["raw_text"] = raw
            md["gt_hit"] = hit
            out.write(json.dumps(record, ensure_ascii=False) + "\n")
            out.flush()
            stats["annotated_ok"] += 1

    gt_rate = stats["gt_hit"] / stats["gt_total"] if stats["gt_total"] else None
    summary = {
        "input": str(Path(args.input).resolve()),
        "output": str(annotated_path),
        "model": args.model,
        "base_url": args.base_url,
        "prompt_version": PROMPT_VERSION,
        "shard": {"index": args.shard_index, "num_shards": args.num_shards},
        "dry_run": args.dry_run,
        "gt_hit_rate_reference": gt_rate,
        **stats,
    }
    summary_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2))
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
