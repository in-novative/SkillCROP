#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""汇总官方流水线 SR + latency + token 成本，输出明细 CSV 与论文对比表。

口径：SR 来自官方 evaluate（error 实例按错误计）；成本只统计成功实例。
"""
import csv
import glob
import json
import os
from collections import defaultdict

import numpy as np

OFFICIAL = os.environ.get("SRAGENTS_HOME", "external/SR-Agents")
WS = os.environ.get("WS", "results/official_runs")
OUT = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                   "results/official")

DS_ORDER = ["theoremqa", "logicbench", "toolqa", "medcalcbench", "champ",
            "bigcodebench"]
PAPER = {
    "Qwen3-4B": {
        "llm_direct": [50.7, 75.0, 25.6, 22.0, 56.1, 36.4],
        "oracle_skill": [69.7, 85.1, 47.1, 73.5, 70.9, 45.5],
        "bm25_top1": [64.0, 69.1, 30.2, 36.1, 68.6, 41.5],
        "bm25_select": [63.1, 70.0, 39.0, 65.7, 62.3, 39.7],
        "progressive_disclosure": [52.7, 65.7, 26.7, 45.0, 60.1, 37.7],
    },
    "Llama-3.1-8B-Instruct": {
        "llm_direct": [32.4, 54.6, 16.7, 26.9, 22.4, 32.3],
        "oracle_skill": [49.4, 69.5, 23.3, 62.0, 40.8, 35.2],
        "bm25_top1": [36.5, 58.3, 13.6, 36.7, 27.8, 34.2],
        "bm25_select": [35.1, 53.8, 19.4, 57.0, 24.7, 32.1],
        "progressive_disclosure": [36.9, 50.0, 16.4, 59.6, 25.1, 31.4],
    },
}
METHOD_LABEL = {
    "llm_direct": "LLM Direct",
    "oracle_skill": "Oracle Skill",
    "bm25_top1": "Full-Skill Inj (BM25 top1)",
    "bm25_select": "LLM Selection (BM25 top50)",
    "progressive_disclosure": "Progressive Disclosure",
    "calib_top3": "Calibration top3 (Ours)",
}


def main():
    acc = {}
    for f in glob.glob(os.path.join(WS, "eval", "*", "*", "*.json")):
        ds = os.path.basename(os.path.dirname(os.path.dirname(f)))
        model = os.path.basename(os.path.dirname(f))
        method = os.path.splitext(os.path.basename(f))[0]
        d = json.load(open(f))
        m = d.get("metrics", {})
        acc[(model, method, ds)] = (m.get("correct", 0), m.get("total", 0))

    cost = defaultdict(list)
    err_cnt = defaultdict(int)
    for f in glob.glob(os.path.join(WS, "inference", "*", "*", "*.jsonl")):
        ds = os.path.basename(os.path.dirname(os.path.dirname(f)))
        model = os.path.basename(os.path.dirname(f))
        method = os.path.splitext(os.path.basename(f))[0]
        with open(f, encoding="utf-8") as fh:
            for line in fh:
                line = line.strip()
                if not line:
                    continue
                r = json.loads(line)
                if r.get("error"):
                    err_cnt[(model, method, ds)] += 1
                    continue
                meta = r.get("meta") or {}
                u = meta.get("usage") or {}
                cost[(model, method, ds)].append({
                    "ptok": u.get("prompt_tokens", 0),
                    "ctok": u.get("completion_tokens", 0),
                    "calls": u.get("llm_calls", 0),
                    "llm_ms": u.get("llm_wall_ms", 0.0),
                    "wall_ms": meta.get("instance_wall_ms", 0.0),
                })

    os.makedirs(OUT, exist_ok=True)
    triples = sorted({(mo, mm, ds) for (mo, mm, ds) in set(cost) | set(acc)},
                     key=lambda x: (x[0], DS_ORDER.index(x[2]), x[1]))
    rows = []
    for model, method, ds in triples:
        recs = cost.get((model, method, ds), [])
        c, t = acc.get((model, method, ds), (0, 0))
        n_err = err_cnt.get((model, method, ds), 0)
        row = {"model": model, "method": method, "dataset": ds,
               "correct": c, "total": t,
               "sr": round(c / t, 4) if t else "",
               "n_ok_cost": len(recs), "n_error": n_err}
        if recs:
            for k, dst in [("ptok", "ptok_mean"), ("ctok", "ctok_mean"),
                           ("calls", "calls_mean"), ("llm_ms", "llm_s_mean"),
                           ("wall_ms", "wall_s_mean")]:
                row[dst] = round(float(np.mean([r[k] for r in recs])), 1)
            row["wall_s_p95"] = round(float(np.percentile(
                [r["wall_ms"] for r in recs], 95)) / 1000, 1)
        rows.append(row)
    fields = list(rows[0].keys()) if rows else ["model", "method", "dataset"]
    with open(os.path.join(OUT, "cost_detail.csv"), "w", newline="",
              encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(rows)

    for model in ["Qwen3-4B", "Llama-3.1-8B-Instruct"]:
        print(f"\n{'=' * 110}\n{model}  任务成功率 (%)  [ours]  末列=论文 Average\n{'=' * 110}")
        hdr = f"{'method':<28}" + "".join(f"{d[:9]:>12}" for d in DS_ORDER) + f"{'Avg':>7}{'PAPER':>7}"
        print(hdr)
        for method in ["llm_direct", "oracle_skill", "bm25_top1",
                       "bm25_select", "progressive_disclosure", "calib_top3"]:
            line = f"{METHOD_LABEL[method]:<28}"
            vals = []
            for ds in DS_ORDER:
                c, t = acc.get((model, method, ds), (0, 0))
                v = 100 * c / t if t else float("nan")
                vals.append(v)
                line += f"{v:>12.1f}"
            avg = float(np.nanmean(vals))
            line += f"{avg:>7.1f}"
            pv = PAPER.get(model, {}).get(method)
            line += (f"{np.nanmean(pv):>7.1f}" if pv else "      -")
            print(line)

    print(f"\n{'=' * 110}\n成本总表（成功实例均值；llm_s=LLM 净时长, wall_s=实例墙钟, err%=错误率）\n{'=' * 110}")
    hdr = (f"{'model':<22}{'method':<28}{'ptok':>8}{'ctok':>8}"
           f"{'calls':>6}{'llm_s':>8}{'wall_s':>8}{'p95_s':>7}{'err%':>6}")
    print(hdr)
    groups = defaultdict(list)
    for r in rows:
        groups[(r["model"], r["method"])].append(r)
    for (model, method), rs in sorted(groups.items()):
        have = [r for r in rs if r.get("ptok_mean") is not None]
        label = METHOD_LABEL.get(method, method)
        if not have:
            print(f"{model:<22}{label:<28}{'(无usage数据)':>10}")
            continue
        pt = np.mean([r["ptok_mean"] for r in have])
        ct = np.mean([r["ctok_mean"] for r in have])
        cl = np.mean([r["calls_mean"] for r in have])
        ls = np.mean([r["llm_s_mean"] for r in have]) / 1000
        ws_ = np.mean([r["wall_s_mean"] for r in have]) / 1000
        p95 = np.mean([r["wall_s_p95"] for r in have])
        n_err = sum(r["n_error"] for r in rs)
        n_all = sum(r["n_ok_cost"] + r["n_error"] for r in rs)
        print(f"{model:<22}{label:<28}{pt:>8.0f}{ct:>8.0f}{cl:>6.2f}"
              f"{ls:>8.1f}{ws_:>8.1f}{p95:>7.1f}{100*n_err/max(1,n_all):>6.1f}")
    print(f"\n明细: {OUT}/cost_detail.csv")


if __name__ == "__main__":
    main()
