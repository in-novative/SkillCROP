#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""导出全部端到端实验原始数据到 results/e2e_raw_data.md（从原始文件读取，不手抄）。"""
import glob
import json
import os
from collections import defaultdict
from datetime import datetime

import numpy as np

OFFICIAL = "external/SR-Agents"
WS = os.environ.get("WS", "results/official_runs")
OUT_MD = "results/e2e_raw_data.md"
OUT_JSON = "results/e2e_raw_data.json"

DS_ORDER = ["theoremqa", "logicbench", "toolqa", "medcalcbench", "champ",
            "bigcodebench"]
DS_FULL = {"theoremqa": "TheoremQA (n=747)", "logicbench": "LogicBench (n=760)",
           "toolqa": "ToolQA (n=1430)", "medcalcbench": "MedCalcBench (n=1100)",
           "champ": "CHAMP (n=223)", "bigcodebench": "BigCodeBench (n=1140)"}
METHODS = ["llm_direct", "oracle_skill", "bm25_top1", "bm25_select",
           "progressive_disclosure", "calib_top3"]
METHOD_LABEL = {
    "llm_direct": "LLM Direct",
    "oracle_skill": "Oracle Skill",
    "bm25_top1": "Full-Skill Injection (BM25 top-1)",
    "bm25_select": "LLM Selection (BM25 top-50, select 1)",
    "progressive_disclosure": "Progressive Disclosure (BM25 top-50 pool)",
    "calib_top3": "Calibration top-3 (Ours)",
}
MODELS = ["Qwen3-4B", "Llama-3.1-8B-Instruct"]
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


def main():
    # ---- 采集原始数据 ----
    acc = {}       # (model, method, ds) -> {correct, total, accuracy}
    cost = defaultdict(list)
    err = defaultdict(int)
    for f in glob.glob(f"{WS}/eval/*/*/*.json"):
        ds = os.path.basename(os.path.dirname(os.path.dirname(f)))
        model = os.path.basename(os.path.dirname(f))
        method = os.path.splitext(os.path.basename(f))[0]
        m = json.load(open(f)).get("metrics", {})
        acc[(model, method, ds)] = {"correct": m.get("correct", 0),
                                    "total": m.get("total", 0),
                                    "accuracy": m.get("accuracy", 0.0)}
    for f in glob.glob(f"{WS}/inference/*/*/*.jsonl"):
        ds = os.path.basename(os.path.dirname(os.path.dirname(f)))
        model = os.path.basename(os.path.dirname(f))
        method = os.path.splitext(os.path.basename(f))[0]
        for line in open(f, encoding="utf-8"):
            line = line.strip()
            if not line:
                continue
            r = json.loads(line)
            if r.get("error"):
                err[(model, method, ds)] += 1
                continue
            meta = r.get("meta") or {}
            u = meta.get("usage") or {}
            cost[(model, method, ds)].append(
                {"ptok": u.get("prompt_tokens", 0),
                 "ctok": u.get("completion_tokens", 0),
                 "calls": u.get("llm_calls", 0),
                 "llm_ms": u.get("llm_wall_ms", 0.0),
                 "wall_ms": meta.get("instance_wall_ms", 0.0)})

    # ---- 检索质量 ----
    ret = {}
    calib_ret = "results/official/retrieval"
    for ds in DS_ORDER:
        p = f"{calib_ret}/{ds}-calib.json"
        if os.path.exists(p):
            d = json.load(open(p))
            ret[("calibration", ds)] = d.get("metrics", {})
    bm25_p = f"{WS}/retrieval"
    for ds in DS_ORDER:
        p = f"{bm25_p}/{ds}-bm25.json"
        if os.path.exists(p):
            d = json.load(open(p))
            ret[("bm25", ds)] = d.get("metrics", {})

    # ---- JSON dump ----
    raw = {"generated_at": datetime.now().isoformat(timespec="seconds"),
           "workspace": WS,
           "sr": {f"{m}|{me}|{d}": v for (m, me, d), v in acc.items()},
           "cost_mean": {f"{m}|{me}|{d}": {
               "n_ok": len(v),
               "prompt_tokens": float(np.mean([x["ptok"] for x in v])),
               "completion_tokens": float(np.mean([x["ctok"] for x in v])),
               "llm_calls": float(np.mean([x["calls"] for x in v])),
               "llm_s": float(np.mean([x["llm_ms"] for x in v])) / 1000,
               "wall_s": float(np.mean([x["wall_ms"] for x in v])) / 1000,
               "wall_p95_s": float(np.percentile([x["wall_ms"] for x in v], 95)) / 1000,
           } for (m, me, d), v in cost.items()},
           "error_counts": {f"{m}|{me}|{d}": v for (m, me, d), v in err.items()},
           "retrieval_metrics": {f"{r}|{d}": v for (r, d), v in ret.items()}}
    with open(OUT_JSON, "w", encoding="utf-8") as f:
        json.dump(raw, f, ensure_ascii=False, indent=1)

    # ---- Markdown ----
    L = []
    L.append("# sra-bench 端到端实验原始数据\n")
    L.append(f"- 生成时间：{raw['generated_at']}")
    L.append(f"- 数据目录：`{WS}`（eval/*/*/*.json 为官方 evaluate 输出；"
             f"inference/*/*/*.jsonl 为逐实例推理记录，含 usage/latency）")
    L.append(f"- 机器可读版：`{OUT_JSON}`\n")
    L.append("## 1. 实验设置\n")
    L.append("| 项 | 值 |")
    L.append("|---|---|")
    L.append("| 框架 | 官方 SR-Agents（pip install -e external/SR-Agents） |")
    L.append("| 模型 | Qwen3-4B（vLLM, port 8001）、Llama-3.1-8B-Instruct（vLLM, port 8002） |")
    L.append("| 采样 | temperature 0.7, max_tokens 4096, thinking 关闭（对齐论文） |")
    L.append("| 实例 | 全量 5400（test 全集，六数据集） |")
    L.append("| 判定 | 官方 evaluate（TheoremQA 4% 容差、CHAMP 表达式求值、"
             "BigCodeBench 沙箱 pass@1、ToolQA Finish[] 规范化匹配） |")
    L.append("| 本方法 | Calibration top-3：冻结 artifact（train=2700 拟合，K=6, rank=2, centering）"
             "全量检索 top-3 注入，provider=topk |")
    L.append("| ToolQA 引擎 | react（全部方法；calib_top3 同） |\n")

    L.append("## 2. 任务成功率（原始 correct/total）\n")
    for model in MODELS:
        L.append(f"### {model}\n")
        L.append("| 方法 | " + " | ".join(DS_FULL[d] for d in DS_ORDER) +
                 " | micro | 论文Avg |")
        L.append("|---|" + "---|" * (len(DS_ORDER) + 2))
        for me in METHODS:
            row = [METHOD_LABEL[me]]
            tot_c = tot_n = 0
            for ds in DS_ORDER:
                a = acc.get((model, me, ds))
                if a is None:
                    row.append("—")
                    continue
                tot_c += a["correct"]; tot_n += a["total"]
                row.append(f"{a['correct']}/{a['total']} ({a['accuracy']*100:.2f})")
            row.append(f"{tot_c}/{tot_n} ({100*tot_c/max(1,tot_n):.2f})")
            pv = PAPER.get(model, {}).get(me)
            row.append(f"{np.mean(pv):.1f}" if pv else "—")
            L.append("| " + " | ".join(row) + " |")
        L.append("")

    L.append("## 3. 成本（逐实例均值，仅成功实例）\n")
    for model in MODELS:
        L.append(f"### {model}\n")
        L.append("| 方法 | 输入tok | 输出tok | 调用轮数 | LLM净时s | 墙钟s | P95墙钟s | err实例数 |")
        L.append("|---|---|---|---|---|---|---|---|")
        for me in METHODS:
            rs = [cost[(model, me, ds)] for ds in DS_ORDER
                  if cost.get((model, me, ds))]
            es = sum(err.get((model, me, ds), 0) for ds in DS_ORDER)
            if not rs:
                L.append(f"| {METHOD_LABEL[me]} | — | — | — | — | — | — | {es} |")
                continue
            flat = [x for r in rs for x in r]
            pt = np.mean([x["ptok"] for x in flat])
            ct = np.mean([x["ctok"] for x in flat])
            cl = np.mean([x["calls"] for x in flat])
            ls = np.mean([x["llm_ms"] for x in flat]) / 1000
            ws_ = np.mean([x["wall_ms"] for x in flat]) / 1000
            p95 = np.percentile([x["wall_ms"] for x in flat], 95) / 1000
            L.append(f"| {METHOD_LABEL[me]} | {pt:.0f} | {ct:.0f} | {cl:.2f} | "
                     f"{ls:.1f} | {ws_:.1f} | {p95:.1f} | {es} |")
        L.append("")

    L.append("## 4. 分数据集成本明细\n")
    L.append("| 模型 | 方法 | 数据集 | n_ok | 输入tok | 输出tok | 轮数 | LLM净时s | 墙钟s |")
    L.append("|---|---|---|---|---|---|---|---|---|")
    for model in MODELS:
        for me in METHODS:
            for ds in DS_ORDER:
                v = cost.get((model, me, ds))
                if not v:
                    continue
                L.append(f"| {model} | {METHOD_LABEL[me]} | {ds} | {len(v)} | "
                         f"{np.mean([x['ptok'] for x in v]):.0f} | "
                         f"{np.mean([x['ctok'] for x in v]):.0f} | "
                         f"{np.mean([x['calls'] for x in v]):.2f} | "
                         f"{np.mean([x['llm_ms'] for x in v])/1000:.1f} | "
                         f"{np.mean([x['wall_ms'] for x in v])/1000:.1f} |")
    L.append("")

    L.append("## 5. 检索质量（Skill Hit/Recall，全量 5400 查询）\n")
    L.append("| 检索器 | " + " | ".join(DS_ORDER) + " |")
    L.append("|---|" + "---|" * len(DS_ORDER))
    for rid, keys, label in [("calibration", ["hit@3"], "hit@3"),
                             ("bm25", ["Recall@1", "Recall@5", "Recall@10"],
                              "R@1/R@5/R@10")]:
        cells = []
        for ds in DS_ORDER:
            m = ret.get((rid, ds))
            if not m:
                cells.append("—")
                continue
            vals = [m.get(k) for k in keys if m.get(k) is not None]
            cells.append("/".join(f"{v*100:.2f}" for v in vals) if vals else "—")
        L.append(f"| {rid} {label} | " + " | ".join(cells) + " |")
    L.append("\n（calibration 的完整指标见 `results/official/retrieval/{ds}-calib.json`"
             " 与 `results/e2e/retrieval_metrics.json`；BM25 指标见官方 workspace retrieval/）")

    L.append("\n## 6. 已知数据问题备注\n")
    L.append("- Llama × bm25_top1 × theoremqa/logicbench：服务掉线期产物（747/760 条全为"
             "Connection error，SR=0），待重跑；其余组合 err 率 <6%。")
    L.append("- ToolQA：全方法 SR 0.2–4.9%（论文 16.7–47.1）。ReAct 引擎/few-shot/外部数据"
             "均验证正常；嫌疑为论文以 thinking 模式跑 ToolQA（官方 react 引擎"
             " thinking 每步 8192 token vs 非 thinking 512）。")
    L.append("- 早期自建框架（e2e_v1）与 thinking 验证（e2e_verify）结果未包含在本文件，"
             "归档于 results/ 下对应目录。")

    with open(OUT_MD, "w", encoding="utf-8") as f:
        f.write("\n".join(L) + "\n")
    print(f"已写入 {OUT_MD} 与 {OUT_JSON}")


if __name__ == "__main__":
    main()
