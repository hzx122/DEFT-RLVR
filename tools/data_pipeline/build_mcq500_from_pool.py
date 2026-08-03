#!/usr/bin/env python3
"""构建因果 MCQ 500 题真实测试集(mcq100 为子集, 与训练 5000 零重叠, internal:waymo=50:50)。

数据类型与 mcq100 逐字一致: 直接复用 mcq100 母本(core100, 100 条)作为子集, 再从 1w MCQ
池(与 core100 同构、同 codebook K=8192、6 选 1、cv-distractor)抽 400 新题, 按
(source, cls) 分层抽样, 使最终 500 题 internal/waymo 各 250, cls 比例 stop:brake:sharp =
55:30:15(与 mcq100 一致)。token 级排除训练 5000 题 + core100, 防评测泄漏(沿用
build_causal_mcq_rl_data.py 去重思路, token 唯一故用 token 而非轨迹指纹即可)。

输出: outputs/causal_mcq_500_<date>/03_mcq/causal_mcq_500.jsonl(500 行, 与 core100 同格式,
直接喂 annotate_vllm_mcq.py --input) + build_mcq500_summary.json。
"""
from __future__ import annotations

import argparse
import json
import random
from collections import defaultdict
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[2]


def _token(r: dict[str, Any]) -> str | None:
    t = r.get("token")
    if not t:
        return None
    return str(t)


def _src_cls(r: dict[str, Any]) -> tuple[str, str]:
    cm = r.get("causal_meta") or {}
    return str(cm.get("source") or ""), str(cm.get("cls") or "")


def _load_jsonl(p: str) -> list[dict[str, Any]]:
    out = []
    with open(p, encoding="utf-8") as f:
        for ln in f:
            ln = ln.strip()
            if ln:
                out.append(json.loads(ln))
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--core", required=True, help="mcq100 母本 core100.jsonl (100 条, 作为子集)")
    ap.add_argument("--pool", required=True, help="1w MCQ 池 causal_mcq_1w.jsonl (抽新题来源)")
    ap.add_argument("--train", required=True, help="训练 5000 题 jsonl (token 级排除防泄漏)")
    ap.add_argument("--out", required=True, help="输出 mcq500 jsonl")
    ap.add_argument("--num-new", type=int, default=400)
    ap.add_argument("--src-internal", type=int, default=220, help="新题中 internal 条数(总 250=30+220)")
    ap.add_argument("--src-waymo", type=int, default=180, help="新题中 waymo 条数(总 250=70+180)")
    ap.add_argument(
        "--cls-proportions",
        default="stop_from_motion:0.55,hard_brake:0.30,sharp_turn:0.15",
        help="每 source 内 cls 比例(与 mcq100 一致); 余数补到第一个 cls",
    )
    ap.add_argument("--seed", type=int, default=20260714)
    ap.add_argument(
        "--internal-align-hard", action="store_true",
        help="internal 新题改为: 以 core100 的 internal 30 题为锚, 按 causal_meta 难度字段"
             "(brake_ratio/cv_gap/final_speed) 最近邻匹配各取 ~total/30 条, 使分布对齐 30 题"
             "的难度(而非分层 cls)。waymo 仍走分层。",
    )
    ap.add_argument(
        "--align-fields", default="brake_ratio,cv_gap,final_speed",
        help="--internal-align-hard 用的难度字段(逗号分隔)。",
    )
    args = ap.parse_args()

    # 1. core100 子集 + token/ id
    core = _load_jsonl(args.core)
    core_ids = [str(r.get("id") or _token(r) or "") for r in core]
    core_id_set = set(core_ids)
    core_toks = {t for r in core if (t := _token(r))}
    print(f"[core] records={len(core)} unique_tokens={len(core_toks)} ids={len(core_id_set)}")

    # 2. 训练 token 排除集
    train_toks: set[str] = set()
    with open(args.train, encoding="utf-8") as f:
        for ln in f:
            ln = ln.strip()
            if not ln:
                continue
            r = json.loads(ln)
            t = (r.get("extra_info") or {}).get("token") or _token(r)
            if t:
                train_toks.add(str(t))
    print(f"[train] tokens={len(train_toks)}")

    exclude = train_toks | core_toks

    # 3. 池排除 (train ∪ core), 按 (source, cls) 分桶
    buckets: dict[tuple[str, str], list[dict[str, Any]]] = defaultdict(list)
    seen: set[str] = set()
    dropped = 0
    for r in _load_jsonl(args.pool):
        t = _token(r)
        if not t or t in exclude or t in seen:
            dropped += 1
            continue
        seen.add(t)
        buckets[_src_cls(r)].append(r)
    print(f"[pool] after_exclude={len(seen)} dropped={dropped}")

    # 4. 按 (source, cls) 分层抽样: 每 source 内 cls 比例 55/30/15
    cls_prop: dict[str, float] = {}
    for part in args.cls_proportions.split(","):
        k, v = part.split(":")
        cls_prop[k.strip()] = float(v)

    src_targets = {"internal": args.src_internal, "waymo": args.src_waymo}
    rng = random.Random(args.seed)
    new_records: list[dict[str, Any]] = []
    plan: dict[str, dict[str, int]] = {}

    # internal 难度对齐模式: 以 core100 internal 30 题为锚, NN 匹配选 total 条
    if args.internal_align_hard and args.src_internal > 0:
        fields = [f.strip() for f in args.align_fields.split(",") if f.strip()]
        anchors = [r for r in core if (r.get("causal_meta") or {}).get("source") == "internal"]
        # internal 池(所有 cls 合并)
        ipool = []
        for (s, c), recs in buckets.items():
            if s == "internal":
                ipool.extend(recs)

        def _vec(r):
            cm = r.get("causal_meta") or {}
            v = [cm.get(fld) for fld in fields]
            return None if any(x is None for x in v) else [float(x) for x in v]

        avec = [vv for vv in (_vec(r) for r in anchors) if vv]
        pvec = [(r, _vec(r)) for r in ipool]
        pvec = [(r, v) for r, v in pvec if v is not None]
        if len(pvec) < args.src_internal:
            raise SystemExit(f"[err] internal 硬度可匹配池 {len(pvec)} < 需 {args.src_internal}")
        # z-score 归一(用 pool 统计), 使各字段尺度可比
        import statistics
        means = [statistics.mean([v[i] for _, v in pvec]) for i in range(len(fields))]
        stds = [statistics.pstdev([v[i] for _, v in pvec]) or 1.0 for i in range(len(fields))]
        az = [[(a[i] - means[i]) / stds[i] for i in range(len(fields))] for a in avec]
        pz = [[(v[i] - means[i]) / stds[i] for i in range(len(fields))] for _, v in pvec]
        pidx = list(range(len(pvec)))
        used: set[int] = set()
        chosen_idx: list[int] = []
        # round-robin: 每个 anchor 轮流取最近的未用 pool, 共 total 轮
        for k in range(args.src_internal):
            a = az[k % len(az)]
            best, bd = -1, float("inf")
            for j in pidx:
                if j in used:
                    continue
                v = pz[j]
                d = sum((a[i] - v[i]) ** 2 for i in range(len(fields)))
                if d < bd:
                    bd, best = d, j
            if best < 0:
                break
            used.add(best); chosen_idx.append(best)
        new_internal = [pvec[j][0] for j in chosen_idx]
        from collections import Counter as _C
        plan["internal"] = dict(_C((r.get("causal_meta") or {}).get("cls") for r in new_internal))
        new_records.extend(new_internal)
        print(f"[align-hard] internal: anchors={len(az)} pool={len(pvec)} "
              f"chosen={len(new_internal)} cls={dict(_C((r.get('causal_meta') or {}).get('cls') for r in new_internal))}")
        # waymo 仍走分层(下面的 src 循环只处理 waymo)
        src_targets = {"waymo": args.src_waymo}

    for src, total in src_targets.items():
        per_cls: dict[str, int] = {}
        assigned = 0
        for i, (cls, p) in enumerate(cls_prop.items()):
            n = int(round(total * p))
            if i == 0:  # 第一个 cls 吃余数, 保证加和==total
                n = total - (sum(int(round(total * x)) for x in list(cls_prop.values())[1:]))
            per_cls[cls] = n
            assigned += n
        assert assigned == total, f"{src} cls 分配 {assigned} != {total}"
        plan[src] = per_cls
        for cls, n in per_cls.items():
            b = buckets.get((src, cls), [])
            if len(b) < n:
                raise SystemExit(f"[err] {src}/{cls} 池内仅 {len(b)} < 需 {n}; 调比例或扩池")
            rng.shuffle(b)
            new_records.extend(b[:n])
    print(f"[plan] {json.dumps(plan, ensure_ascii=False)} new={len(new_records)}")

    rng.shuffle(new_records)

    # 5. 拼接 core(100 原序) + new(400)
    out_records = list(core) + new_records
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", encoding="utf-8") as f:
        for r in out_records:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    # 6. 校验 + summary
    out_ids = [str(r.get("id") or _token(r) or "") for r in out_records]
    out_toks = [_token(r) for r in out_records]
    src_dist = defaultdict(int)
    cls_dist = defaultdict(int)
    for r in out_records:
        s, c = _src_cls(r)
        src_dist[s] += 1
        cls_dist[c] += 1
    out_tok_set = {t for t in out_toks if t}
    train_overlap = len(out_tok_set & train_toks)
    core_in_out = len(core_id_set & set(out_ids))

    summary = {
        "total": len(out_records),
        "core_subset_size": len(core),
        "core_ids_all_in_output": core_in_out == len(core_id_set),
        "new_records": len(new_records),
        "source_distribution": dict(src_dist),
        "cls_distribution": dict(cls_dist),
        "per_source_cls_plan": plan,
        "unique_tokens_in_output": len(out_tok_set),
        "train_token_overlap": train_overlap,
        "seed": args.seed,
        "inputs": {"core": args.core, "pool": args.pool, "train": args.train},
        "output": str(out_path),
    }
    sum_path = out_path.parent / "build_mcq500_summary.json"
    sum_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")

    # asserts
    assert len(out_records) == 500, f"行数 {len(out_records)} != 500"
    assert core_in_out == len(core_id_set), "core100 未全含"
    assert train_overlap == 0, f"与训练重叠 {train_overlap} != 0"
    assert src_dist.get("internal", 0) == 250 and src_dist.get("waymo", 0) == 250, \
        f"source != 250/250: {dict(src_dist)}"
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    print(f"[ok] wrote {out_path} (500 records, core100⊆, train overlap 0, 250/250)")


if __name__ == "__main__":
    main()
