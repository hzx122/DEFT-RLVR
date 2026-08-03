#!/usr/bin/env python3
"""RL 两轮蒸馏标注 → VL-unified SFT jsonl 的薄适配器。

把 annotate_distill_twoturn_local 产出的 annotated_distill_twoturn.jsonl 转成
vl_unified_to_verl.py 能吃的 VL-unified 格式(conversations), 供下游
`vl_unified_to_verl.py --target sft --serialize-cols --merge-system` 产 SFT parquet。

输入(annotated_distill_twoturn 记录, = shipped RL 记录 + distill_annotation):
  - prompt = [system, user]  user.content = Part1 文本(含 <video>×3)
  - extra_info.options_prompt = Part2 候选文本
  - videos = [{video: file://...mp4, ...}, x3]
  - distill_annotation.part1_raw_text / part2_raw_text  (397B teacher 两段 CoT)

输出 VL-unified 记录:
  - video = [file://...mp4, ...]            # 字段名 video(单数), 值为 file_uri 串列表
    (vl_unified_to_verl._media 读 record["video"], _video_item 接受 str → {video:file_uri,...})
  - conversations = [
      {from:"human", value: <Part1 文本, 含 <video>>},          # student 见 <video>, verl 用 videos 字段渲染
      {from:"gpt",   value: part1_raw_text},
      {from:"human", value: options_prompt},
      {from:"gpt",   value: part2_raw_text},
    ]
    (不含 system turn; 下游 --merge-system 把 vl_unified_to_verl.SYSTEM_PROMPT 并进首条 user,
     与 teacher 见到的 system=SYSTEM_PROMPT 同款, student/teacher 一致)

零影响: 全新文件。只 import vl_unified_to_verl.SYSTEM_PROMPT(常量, 不调其转换逻辑);
转换逻辑本脚本自写(因 shipped RL 格式与 参考实现 annotated_mcq 不同阶段, extract_coldstart_sft_causal
依赖 mcq 候选块读不了 shipped 数据, 故需此薄桥)。
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[2]
import sys
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))


def _video_uris(record: dict[str, Any]) -> list[str]:
    """从 record['videos'] 抽出 file:// mp4 URI 列表(字段名 videos→video 适配 _media)。"""
    out: list[str] = []
    for item in record.get("videos") or []:
        url = item.get("video") if isinstance(item, dict) else item
        if isinstance(url, dict):
            url = url.get("path") or url.get("video")
        if isinstance(url, str) and url:
            out.append(url if url.startswith("file://") else f"file://{url}")
    return out


def convert_record(record: dict[str, Any]) -> dict[str, Any] | None:
    ann = record.get("distill_annotation") or {}
    part1 = ann.get("part1_raw_text")
    part2 = ann.get("part2_raw_text")
    if not part1 or not part2:
        return None

    prompt = record.get("prompt") or []
    if not isinstance(prompt, list) or len(prompt) < 2:
        return None
    user_msg = prompt[1]
    part1_text = user_msg.get("content") if isinstance(user_msg, dict) else ""
    if not isinstance(part1_text, str) or "<video>" not in part1_text:
        return None

    ei = record.get("extra_info") or {}
    options_prompt = ei.get("options_prompt") or ""
    if not options_prompt:
        return None

    videos = _video_uris(record)
    if not videos:
        return None

    token = str(ei.get("token") or record.get("token") or record.get("id") or "")
    return {
        "token": token,
        "video": videos,
        "conversations": [
            {"from": "human", "value": part1_text},
            {"from": "gpt", "value": part1},
            {"from": "human", "value": options_prompt},
            {"from": "gpt", "value": part2},
        ],
        "metadata": {
            "mix_source": "causal_mcq_distill_twoturn",
            "task_type": "causal_mcq_twoturn",
            "source_token": token,
        },
    }


def main() -> None:
    ap = argparse.ArgumentParser(description="annotated RL two-turn distill -> VL-unified SFT jsonl")
    ap.add_argument("--input", required=True, type=Path)
    ap.add_argument("--output", required=True, type=Path)
    args = ap.parse_args()

    args.output.parent.mkdir(parents=True, exist_ok=True)
    n_in = n_out = n_skip = 0
    with args.input.open("r", encoding="utf-8") as fin, args.output.open("w", encoding="utf-8") as fout:
        for line in fin:
            if not line.strip():
                continue
            n_in += 1
            rec = json.loads(line)
            conv = convert_record(rec)
            if conv is None:
                n_skip += 1
                continue
            fout.write(json.dumps(conv, ensure_ascii=False) + "\n")
            n_out += 1
    print(json.dumps({
        "input": str(args.input), "output": str(args.output),
        "read": n_in, "written": n_out, "skipped": n_skip,
    }, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
