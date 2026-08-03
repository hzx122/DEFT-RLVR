#!/usr/bin/env python3
"""从已标注并通过 strict 过滤的因果 MCQ 记录中，产出冷启动 SFT 语料（VL-unified 格式）。

输入：annotated mcq jsonl（已过滤 strict-correct），每条包含：
  - video / conversations / velocity / acceleration / his_trajectory / instruction
  - mcq（选项、oracle 等）
  - mcq_annotation（teacher 的 part1_raw_text / part2_raw_text）

输出：VL-unified jsonl，conversations 替换为 MCQ 两轮对话（C1 原样 teacher 输出）：
  - 单轮: human(turn-1 MCQ prompt) + gpt(teacher part1_raw_text)
  - 双轮: 上述 + human(turn-2 candidate match) + gpt(teacher part2_raw_text)

复用 mcq_prompts 构建 part1/part2 文本；teacher 当时看到的 prompt 和 student 看到的 prompt
文本部分一致（student 用 <video> 标签替代 teacher 的逐帧 data-URI）。
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

_REPO_ROOT = Path(__file__).resolve().parents[2]

# 复用 mcq_prompts —— 和 teacher 标注时完全一致的文本
import sys

if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from tools.cot_annotation.mcq_prompts import (  # noqa: E402
    build_mcq_part1_prompt,
    build_mcq_part2_prompt,
)

# student prompt 里 <video> 标签的相机标签（保持和原始 VL-unified conversation 一致）
_CAMERA_LABELS = (
    "Video 1 (front-left camera): <video>\n"
    "Video 2 (front camera): <video>\n"
    "Video 3 (front-right camera): <video>"
)

# 复用 annotate_vllm_unified 里的 state_text
from tools.cot_annotation.annotate_vllm_unified import state_text  # noqa: E402


_PROMPT_VERSION = 4
_COT_STYLE = "causal"


def ensure_think_wrapped(text: str) -> str:
    """teacher（Qwen3.5）chat template 把开头的 `<think>` 作为 generation prefix 注入，
    所以返回的 content 从 think 正文直接开始、到 `</think>` 结束（缺开头标签）。
    student（Qwen3-VL-8B-Instruct）template 不注入，且现有 SFT 数据（235B 标注）的 gpt
    自包含完整 `<think>...</think>`。这里补回开头 `<think>\\n`，让 think 标签配对、格式统一。
    不改任何正文内容。"""
    stripped = text.lstrip()
    if stripped.startswith("<think>"):
        return text
    if "</think>" in text:
        return "<think>\n" + text
    return text  # 无 think 标签（极少），原样保留


def build_turn1_human(record: dict[str, Any]) -> str:
    """构建 student SFT 的 turn-1 human 消息（<video> + scene + part1 指令）。

    文本部分和 teacher 当时看到的 build_mcq_part1_prompt 返回值完全一致；
    区别仅在于 teacher 看到的是逐帧 data-URI，student 看到的是 <video> 标签。
    """
    ego_text = state_text(record)
    mcq = record["mcq"]
    part1_text = build_mcq_part1_prompt(ego_text, mcq, _COT_STYLE, _PROMPT_VERSION)
    return f"{_CAMERA_LABELS}\n\n{part1_text}"


def build_turn2_human(record: dict[str, Any]) -> str:
    """构建 student SFT 的 turn-2 human 消息（候选人坐标 + 匹配指令）。"""
    mcq = record["mcq"]
    return build_mcq_part2_prompt(mcq, include_action_label=False,
                                  style=_COT_STYLE, version=_PROMPT_VERSION)


def extract_conversations(record: dict[str, Any], include_turn2: bool) -> list[dict[str, str]]:
    """返回新的 conversations 列表（human/gpt 对）。

    include_turn2=False → 单轮 [human_t1, gpt_t1]
    include_turn2=True  → 双轮 [human_t1, gpt_t1, human_t2, gpt_t2]
    """
    ann = record["mcq_annotation"]
    convs: list[dict[str, str]] = [
        {"from": "human", "value": build_turn1_human(record)},
        {"from": "gpt", "value": ensure_think_wrapped(ann["part1_raw_text"])},
    ]
    if include_turn2:
        convs.append({"from": "human", "value": build_turn2_human(record)})
        convs.append({"from": "gpt", "value": ensure_think_wrapped(ann["part2_raw_text"])})
    return convs


def build_sft_record(record: dict[str, Any], include_turn2: bool,
                     output_media_root: str | None = None) -> dict[str, Any]:
    """从一条 annotated record 构建一条 cold-start SFT VL-unified record。

    保留原始 record 的 id/token/dataset_name/video/velocity/acceleration/his_trajectory/
    gt_trajectory/future_trajectory/navigation/cot_output/metadata/front_*_camera_paths/causal_meta。
    替换 conversations 为新的 SFT conversations。
    """
    keep_fields = [
        "id", "token", "dataset_name", "video", "instruction",
        "velocity", "acceleration", "his_trajectory", "gt_trajectory",
        "future_trajectory", "navigation", "cot_output",
        "front_left_camera_paths", "front_camera_paths", "front_right_camera_paths",
    ]
    sft = {}
    for k in keep_fields:
        if k in record:
            sft[k] = record[k]

    # conversations: 替换为 MCQ SFT 对话
    sft["conversations"] = extract_conversations(record, include_turn2)

    # metadata: 复制原始 metadata + 追加 cold-start 标记
    meta = dict(record.get("metadata", {}))
    meta["coldstart_sft_turn_mode"] = "turn1_turn2" if include_turn2 else "turn1_only"
    meta["coldstart_sft_teacher"] = "qwen35-397b-mcq-teacher"
    meta["coldstart_sft_cot_style"] = "causal_c1_verbatim"
    meta["coldstart_sft_prompt_version"] = _PROMPT_VERSION
    meta["strict_correct"] = True
    # 保留 causal_meta（cv_gap / class 等信息）供下游过滤
    meta["causal_meta"] = record.get("causal_meta", {})
    sft["metadata"] = meta

    # 如果指定了 media root 且 record 里有 media 路径，可以选择更新（默认保留原路径）
    if output_media_root is not None:
        # 当前 1w 的 video 路径已指向媒体目录，保持不变
        pass

    return sft


def main() -> None:
    ap = argparse.ArgumentParser(
        description="Extract cold-start SFT causal data from annotated strict-correct MCQ records"
    )
    ap.add_argument("--input", type=Path, required=True,
                    help="annotated mcq jsonl (strict-correct filtered)")
    ap.add_argument("--output", type=Path, required=True,
                    help="output VL-unified jsonl for SFT")
    ap.add_argument("--mode", choices=["turn1_only", "turn1_turn2"], required=True,
                    help="turn1_only: 单轮[human_t1 + gpt_t1]; "
                         "turn1_turn2: 双轮[human_t1 + gpt_t1 + human_t2 + gpt_t2]")
    args = ap.parse_args()

    args.output.parent.mkdir(parents=True, exist_ok=True)
    include_turn2 = (args.mode == "turn1_turn2")

    n = 0
    with args.input.open(encoding="utf-8") as fi, args.output.open("w", encoding="utf-8") as fo:
        for line in fi:
            line = line.strip()
            if not line:
                continue
            record = json.loads(line)
            sft = build_sft_record(record, include_turn2)
            fo.write(json.dumps(sft, ensure_ascii=False) + "\n")
            n += 1

    print(json.dumps(
        {"mode": args.mode, "input": str(args.input), "output": str(args.output),
         "records": n}, ensure_ascii=False))


if __name__ == "__main__":
    main()
