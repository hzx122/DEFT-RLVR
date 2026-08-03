#!/usr/bin/env python3
"""用 397b vLLM teacher 对通用 VQA（MMFineReason VL-unified record）重新标注 CoT。

走链路 (2)：通用 VQA 不需要 MCQ 架构 / 自车状态 / oracle / verifier。本质就是
「给图 + 问题 → 397b 回答（含 <think>）」，C1 原样把完整输出当作 student 的 gpt target，
**不做对错过滤**（用户明确：通用 400 标完直接留，只要格式有效）。

输入：MMFineReason VL-unified jsonl（conversations[0]=human 问题含 <image>；image[].path）。
输出：同结构 VL-unified jsonl，conversations[1].gpt 替换为 397b 新标注。

复用 annotate_vllm_unified 的 image_to_data_uri / call_vllm / iter_jsonl（不改旧文件）。
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path
from types import SimpleNamespace
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) in sys.path:
    sys.path = [p for p in sys.path if p != str(REPO_ROOT)]
sys.path.insert(0, str(REPO_ROOT))

from tools.cot_annotation.annotate_vllm_unified import (  # noqa: E402
    image_to_data_uri,
    call_vllm,
    iter_jsonl,
)

PROMPT_VERSION = "general_vqa_397b_v1"

# 通用推理 system prompt：要求先 <think> 再给出最终答案。与 MMFineReason 单层 think/answer 风格一致。
SYSTEM_PROMPT = (
    "You are a careful multimodal reasoning assistant. Look at the image and answer the "
    "question. Think step by step inside <think> </think>, then give the final answer clearly."
)


def build_messages(record: dict[str, Any]) -> list[dict[str, Any]]:
    """从 VL-unified record 构建 OpenAI chat messages（图 base64 + 问题文本）。

    human value 自带 <image> 占位与题面；把 <image> 占位移除（图以 image_url 单独传），
    题面其余原样保留。"""
    human_val = record["conversations"][0]["value"]
    question_text = human_val.replace("<image>", "").strip()

    content: list[dict[str, Any]] = []
    for img in record.get("image", []):
        path = img.get("path")
        if path and os.path.exists(path):
            content.append({"type": "image_url", "image_url": {"url": image_to_data_uri(path)}})
    content.append({"type": "text", "text": question_text})

    return [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": content},
    ]


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="397b general VQA re-annotation (C1 verbatim, no filter)")
    p.add_argument("--input", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--base-url", default="http://localhost:8035/v1")
    p.add_argument("--model", default="qwen35-397b-mcq-teacher")
    p.add_argument("--api-key", default="EMPTY")
    p.add_argument("--temperature", type=float, default=1.0)
    p.add_argument("--top-p", type=float, default=1.0)
    p.add_argument("--top-k", type=int, default=None)
    p.add_argument("--max-tokens", type=int, default=8192)
    p.add_argument("--retries", type=int, default=3)
    p.add_argument("--retry-sleep", type=float, default=2.0)
    p.add_argument("--request-timeout", type=float, default=600.0)
    p.add_argument("--num-shards", type=int, default=1)
    p.add_argument("--shard-index", type=int, default=0)
    p.add_argument("--resume", action="store_true")
    p.add_argument("--limit", type=int, default=None)
    p.add_argument("--workers", type=int, default=8, help="本地并发请求数（线程）")
    return p.parse_args()


def ensure_think_wrapped(text: str) -> str:
    """teacher chat template 把开头 `<think>` 作为 generation prefix 注入，content 缺开头标签。
    补回 `<think>\\n` 让 think 标签配对、与现有 SFT 数据（235B 自包含 think）格式统一。"""
    stripped = text.lstrip()
    if stripped.startswith("<think>"):
        return text
    if "</think>" in text:
        return "<think>\n" + text
    return text


def annotate_one(client: Any, margs: SimpleNamespace, record: dict[str, Any]) -> dict[str, Any]:
    """标注一条记录，返回新的 VL-unified record（gpt 替换为 397b 输出）。"""
    messages = build_messages(record)
    raw = ensure_think_wrapped(call_vllm(client, margs, messages))

    out = dict(record)
    convs = list(record["conversations"])
    # 保留 human（题面），替换/写入 gpt
    new_convs = [convs[0], {"from": "gpt", "value": raw}]
    out["conversations"] = new_convs

    meta = dict(record.get("metadata", {}))
    meta["coldstart_general_annotator"] = margs.model
    meta["coldstart_general_prompt_version"] = PROMPT_VERSION
    meta["coldstart_general_cot_style"] = "c1_verbatim"
    meta["coldstart_general_no_filter"] = True
    out["metadata"] = meta
    return out


def main() -> None:
    args = parse_args()
    args.output.parent.mkdir(parents=True, exist_ok=True)

    margs = SimpleNamespace(
        model=args.model, temperature=args.temperature, top_p=args.top_p,
        top_k=args.top_k, max_tokens=args.max_tokens, retries=args.retries,
        retry_sleep=args.retry_sleep, extra_body_extra=None,
    )

    from openai import OpenAI
    client = OpenAI(api_key=args.api_key, base_url=args.base_url, timeout=args.request_timeout)

    # resume: 收集已完成的 token
    done: set[str] = set()
    if args.resume and args.output.exists():
        for _, rec in iter_jsonl(args.output):
            done.add(str(rec.get("token") or rec.get("id")))

    # 收集本分片要标的记录
    todo: list[dict[str, Any]] = []
    for line_idx, record in iter_jsonl(args.input):
        if line_idx % args.num_shards != args.shard_index:
            continue
        tok = str(record.get("token") or record.get("id") or line_idx)
        if tok in done:
            continue
        todo.append(record)
        if args.limit is not None and len(todo) >= args.limit:
            break

    print(f"[general-annotate] shard {args.shard_index}/{args.num_shards}: {len(todo)} todo, {len(done)} done")

    from concurrent.futures import ThreadPoolExecutor, as_completed
    open_mode = "a" if (args.resume and args.output.exists()) else "w"
    n_ok = n_fail = 0
    with args.output.open(open_mode, encoding="utf-8") as fo:
        with ThreadPoolExecutor(max_workers=args.workers) as ex:
            futs = {ex.submit(annotate_one, client, margs, r): r for r in todo}
            for fut in as_completed(futs):
                try:
                    out = fut.result()
                    fo.write(json.dumps(out, ensure_ascii=False) + "\n")
                    fo.flush()
                    n_ok += 1
                    if n_ok % 20 == 0:
                        print(f"  ok={n_ok} fail={n_fail}")
                except Exception as exc:  # noqa: BLE001
                    n_fail += 1
                    print(f"  FAIL: {exc}")

    print(json.dumps({"shard": args.shard_index, "ok": n_ok, "fail": n_fail,
                      "output": str(args.output)}, ensure_ascii=False))


if __name__ == "__main__":
    main()
