#!/usr/bin/env python3
"""把 RL jsonl 里 video.mp4 的绝对路径前缀本地化为用户的数据根。

开源数据包解压后, media/ 在用户自选目录下; 但 jsonl 里 videos[*].video 仍是打包机的
绝对路径(file:///data/media/<token>/<cam>/video.mp4)。本脚本把 file://<任意>/media/
前缀统一替换为 file://<data_root>/media/, 让 verl / teacher 标注能从本地读到 mp4。

用法:
  python tools/data_pipeline/localize_paths.py \\
      --jsonl data/causal_mcq_rl_5000_frames_rubrics.jsonl \\
      --data-root /abs/path/to/DEFT-RLVR-data
  # 原地改写; --output 可另存。支持 glob, 多个 --jsonl。

只动 videos[*].video(file:// URI); frame_paths(jpg)不动(开源版不打包 jpg, 字段无害保留)。
幂等: 对已本地化的路径再跑也安全(只匹配 file://.../media/ 前缀)。
"""
from __future__ import annotations

import argparse
import glob
import json
import re
import sys
from pathlib import Path

# 匹配 file://<任意非空>/media/ 前缀(非贪婪到第一个 /media/)。
_MEDIA_PREFIX_RE = re.compile(r"file://[^ \"]*?/media/")


def localize_record(record: dict, new_prefix: str) -> int:
    """原地把 record.videos[*].video 的 media 前缀替换为 new_prefix; 返回替换数。"""
    changed = 0
    videos = record.get("videos")
    if not isinstance(videos, list):
        return 0
    for v in videos:
        if not isinstance(v, dict):
            continue
        url = v.get("video")
        if isinstance(url, str) and _MEDIA_PREFIX_RE.search(url):
            v["video"] = _MEDIA_PREFIX_RE.sub(new_prefix, url)
            changed += 1
    return changed


def localize_file(jsonl: Path, data_root: str, output: Path | None) -> tuple[int, int]:
    new_prefix = f"file://{data_root.rstrip('/')}/media/"
    out = output or jsonl
    n = changed = 0
    tmp = out.with_suffix(out.suffix + ".tmp") if output is None else out.with_suffix(".tmp")
    with jsonl.open("r", encoding="utf-8") as fin, tmp.open("w", encoding="utf-8") as fout:
        for ln in fin:
            if not ln.strip():
                fout.write(ln)
                continue
            record = json.loads(ln)
            changed += localize_record(record, new_prefix)
            fout.write(json.dumps(record, ensure_ascii=False) + "\n")
            n += 1
    tmp.replace(out)
    return n, changed


def main() -> None:
    ap = argparse.ArgumentParser(description="Localize video.mp4 paths in RL jsonl to a data root.")
    ap.add_argument("--jsonl", required=True, action="append", help="jsonl 文件或 glob(可多个 --jsonl)")
    ap.add_argument("--data-root", required=True, help="数据根绝对路径(media/ 在其下); 例 /home/u/DEFT-RLVR-data")
    ap.add_argument("--output", default=None, help="可选: 输出到新文件而非原地改写(每个 --jsonl 一个 --output, 同序)")
    args = ap.parse_args()

    files: list[str] = []
    for pat in args.jsonl:
        matched = glob.glob(pat)
        files.extend(matched if matched else [pat])
    outputs = args.output.split(",") if args.output else [None] * len(files)
    if len(outputs) != len(files):
        raise SystemExit(f"--output 数({len(outputs)}) != jsonl 数({len(files)})")

    tot_n = tot_c = 0
    for f, o in zip(files, outputs):
        p = Path(f)
        if not p.exists():
            print(f"[skip] {f} not found", file=sys.stderr)
            continue
        n, c = localize_file(p, args.data_root, Path(o) if o else None)
        tot_n += n
        tot_c += c
        print(f"[done] {f}: {n} records, {c} video urls localized -> {o or f}", flush=True)
    print(f"== total: {tot_n} records, {tot_c} urls localized (data_root={args.data_root}) ==", flush=True)


if __name__ == "__main__":
    main()
