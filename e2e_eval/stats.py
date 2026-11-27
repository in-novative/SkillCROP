# -*- coding: utf-8 -*-
"""结果汇总：分数据集 SR / micro / macro、bootstrap CI、McNemar+Holm、延迟与 token。"""

import itertools
import json
import math
import os
from collections import defaultdict

import numpy as np

from .config import abs_path

N_BOOT = 10000
SEED = 42


# ---------------- 读取 ----------------
def load_judged(run_dir: str) -> list:
    records = []
    jdir = os.path.join(run_dir, "judged")
    if not os.path.isdir(jdir):
        raise FileNotFoundError(f"未找到判定结果目录：{jdir}。请先运行 judge 阶段。")
    for fn in sorted(os.listdir(jdir)):
        if not fn.endswith(".jsonl"):
            continue
        latest = {}
        with open(os.path.join(jdir, fn), "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                try:
                    rec = json.loads(line)
                except json.JSONDecodeError:
                    continue
                latest[rec["instance_id"]] = rec  # 同实例保留最后一条
        records.extend(latest.values())
    return records


def _is_correct(rec) -> bool:
    # needs_judge 默认按失败计（敏感性口径在 summary 中单列计数）
    return rec.get("judge", {}).get("verdict") == "correct"


# ---------------- bootstrap / 检验 ----------------
def _stratified_ci(groups: dict, mode: str, n_boot=N_BOOT, seed=SEED):
    """groups: {dataset: np.array of 0/1}；mode=micro|macro。返回 (lo, hi)。"""
    rng = np.random.default_rng(seed)
    stats = np.empty(n_boot)
    keys = [k for k, v in groups.items() if len(v)]
    if not keys:
        return (float("nan"), float("nan"))
    for b in range(n_boot):
        if mode == "micro":
            pooled = np.concatenate(
                [groups[k][rng.integers(0, len(groups[k]), len(groups[k]))]
                for k in keys])
            stats[b] = pooled.mean()
        else:
            stats[b] = np.mean([groups[k][rng.integers(
                0, len(groups[k]), len(groups[k]))].mean() for k in keys])
    return tuple(np.quantile(stats, [0.025, 0.975]))


def mcnemar_exact(b: int, c: int) -> float:
    """精确 McNemar（双侧）。b,c 为不一致对计数。"""
    n = b + c
    if n == 0:
        return 1.0
    k = min(b, c)
    p = sum(math.comb(n, i) for i in range(k + 1)) * (0.5 ** n)
    return min(1.0, 2.0 * p)


def holm_adjust(pvals: list) -> list:
    m = len(pvals)
    order = sorted(range(m), key=lambda i: pvals[i])
    adj = [0.0] * m
    running = 0.0
    for rank, i in enumerate(order):
        running = max(running, (m - rank) * pvals[i])
        adj[i] = min(1.0, running)
    return adj


# ---------------- 汇总 ----------------
def summarize(records: list, datasets: list) -> list:
    """每 (model, method) 一行汇总。"""
    rows = []
    for (model, method), recs in itertools.groupby(
            sorted(records, key=lambda r: (r["model"], r["method"])),
            key=lambda r: (r["model"], r["method"])):
        recs = list(recs)
        row = {"model": model, "method": method, "n": len(recs)}
        sr_groups = {}
        for ds in datasets:
            g = [r for r in recs if r["dataset"] == ds]
            if not g:
                continue
            vals = np.array([1 if _is_correct(r) else 0 for r in g])
            sr_groups[ds] = vals
            row[f"sr_{ds}"] = round(float(vals.mean()), 4)
            row[f"n_{ds}"] = len(g)
        if sr_groups:
            micro = np.concatenate(list(sr_groups.values()))
            row["sr_micro"] = round(float(micro.mean()), 4)
            row["sr_macro"] = round(float(np.mean(
                [v.mean() for v in sr_groups.values()])), 4)
            row["ci95_micro"] = _stratified_ci(sr_groups, "micro")
            row["ci95_macro"] = _stratified_ci(sr_groups, "macro")
        ok = [r for r in recs if r.get("status") == "ok"]
        lat = np.array([r["latency_ms_total"] for r in ok]) if ok else np.array([])
        if len(lat):
            row["latency_mean_s"] = round(float(lat.mean() / 1000), 2)
            row["latency_p50_s"] = round(float(np.median(lat) / 1000), 2)
            row["latency_p95_s"] = round(float(np.percentile(lat, 95) / 1000), 2)
        pt = np.array([r["usage"]["prompt_tokens"] for r in ok]) if ok else np.array([])
        ct = np.array([r["usage"]["completion_tokens"] for r in ok]) if ok else np.array([])
        if len(pt):
            row["prompt_tok_mean"] = round(float(pt.mean()), 0)
            row["completion_tok_mean"] = round(float(ct.mean()), 0)
            row["total_tok_mean"] = round(float(pt.mean() + ct.mean()), 0)
        rounds = [r.get("rounds", 0) for r in recs]
        row["rounds_mean"] = round(float(np.mean(rounds)), 2) if rounds else 0
        row["api_fail_rate"] = round(
            sum(1 for r in recs if r.get("status") == "api_fail") / len(recs), 4)
        row["parse_fail_rate"] = round(
            sum(1 for r in recs if r.get("status") == "parse_fail") / len(recs), 4)
        row["needs_judge"] = sum(
            1 for r in recs if r.get("judge", {}).get("verdict") == "needs_judge")
        hits = [r for r in recs if r.get("skill_hit") is not None]
        if hits:
            row["skill_hit_rate"] = round(
                sum(1 for r in hits if r["skill_hit"]) / len(hits), 4)
        rows.append(row)
    return rows


def pairwise_significance(records: list) -> list:
    """同模型下方法两两配对：SR 差、bootstrap CI、McNemar p（Holm 校正）。"""
    out = []
    by_mm = defaultdict(dict)  # model -> instance_id -> {method: rec}
    for r in records:
        by_mm[r["model"]].setdefault(r["instance_id"], {})[r["method"]] = r
    per_model_pairs = defaultdict(list)
    for model, inst_map in by_mm.items():
        methods = sorted({m for d in inst_map.values() for m in d})
        for a, b in itertools.combinations(methods, 2):
            common = [i for i, d in inst_map.items() if a in d and b in d]
            if not common:
                continue
            ya = np.array([1 if _is_correct(inst_map[i][a]) else 0
                           for i in common])
            yb = np.array([1 if _is_correct(inst_map[i][b]) else 0
                           for i in common])
            b01 = int(((ya == 1) & (yb == 0)).sum())
            c10 = int(((ya == 0) & (yb == 1)).sum())
            diff = ya - yb
            rng = np.random.default_rng(SEED)
            boots = np.array([diff[rng.integers(0, len(diff), len(diff))].mean()
                              for _ in range(N_BOOT)])
            lo, hi = np.quantile(boots, [0.025, 0.975])
            per_model_pairs[model].append({
                "model": model, "method_a": a, "method_b": b,
                "n_common": len(common),
                "sr_a": round(float(ya.mean()), 4), "sr_b": round(float(yb.mean()), 4),
                "sr_delta_a_minus_b": round(float(diff.mean()), 4),
                "ci95_delta": (round(float(lo), 4), round(float(hi), 4)),
                "mcnemar_b(a1b0)": b01, "mcnemar_c(a0b1)": c10,
                "p_mcnemar": mcnemar_exact(b01, c10),
            })
    for model, pairs in per_model_pairs.items():
        padj = holm_adjust([p["p_mcnemar"] for p in pairs])
        for p, adj in zip(pairs, padj):
            p["p_mcnemar_holm"] = round(adj, 5)
            out.append(p)
    return out


# ---------------- 输出 ----------------
def _fmt_ci(ci):
    try:
        lo, hi = float(ci[0]), float(ci[1])
    except (TypeError, IndexError):
        return "-"
    if math.isnan(lo) or math.isnan(hi):
        return "-"
    return f"[{lo:.3f},{hi:.3f}]"


def _md_table(headers: list, rows: list) -> str:
    lines = ["| " + " | ".join(headers) + " |",
             "|" + "|".join(["---"] * len(headers)) + "|"]
    for r in rows:
        lines.append("| " + " | ".join(str(r.get(h, "")) for h in headers) + " |")
    return "\n".join(lines) + "\n"


def write_reports(cfg: dict, out_dir: str = None):
    run_dir = abs_path(cfg, cfg["run"]["dir"])
    out_dir = out_dir or os.path.join(run_dir, "report")
    os.makedirs(out_dir, exist_ok=True)
    records = load_judged(run_dir)
    datasets = cfg["data"]["datasets"]
    rows = summarize(records, datasets)
    pairs = pairwise_significance(records)

    ds_headers = [x for d in datasets for x in (f"sr_{d}", f"n_{d}")]
    base_headers = ["model", "method", "n", "sr_micro", "ci95_micro",
                    "sr_macro", "ci95_macro"] + ds_headers + \
                   ["latency_mean_s", "latency_p50_s", "latency_p95_s",
                    "prompt_tok_mean", "completion_tok_mean", "total_tok_mean",
                    "rounds_mean", "skill_hit_rate",
                    "api_fail_rate", "parse_fail_rate", "needs_judge"]
    md_rows = [{**r, "ci95_micro": _fmt_ci(r.get("ci95_micro")),
                "ci95_macro": _fmt_ci(r.get("ci95_macro"))} for r in rows]
    md = "# sra-bench 端到端评测报告\n\n## 1. 成功率与成本汇总\n\n"
    md += _md_table(base_headers, md_rows)
    md += "\n## 2. 方法两两显著性（McNemar 精确检验，Holm 校正）\n\n"
    sig_headers = ["model", "method_a", "method_b", "n_common", "sr_a", "sr_b",
                   "sr_delta_a_minus_b", "ci95_delta", "p_mcnemar",
                   "p_mcnemar_holm"]
    sig_rows = [{**p, "ci95_delta": _fmt_ci(p["ci95_delta"])} for p in pairs]
    md += _md_table(sig_headers, sig_rows)
    md += ("\n说明：needs_judge 按失败计入 SR；如需判官 LLM 兜底，"
           "配置 judge.judge_llm 后重跑 judge 与 report。\n")

    with open(os.path.join(out_dir, "summary.md"), "w", encoding="utf-8") as f:
        f.write(md)
    import csv
    with open(os.path.join(out_dir, "summary.csv"), "w", newline="",
              encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=base_headers, extrasaction="ignore")
        w.writeheader()
        for r in rows:
            r = dict(r)
            for k in ("ci95_micro", "ci95_macro"):
                if k in r:
                    r[k] = _fmt_ci(r[k])
            w.writerow(r)
    with open(os.path.join(out_dir, "significance.csv"), "w", newline="",
              encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=sig_headers, extrasaction="ignore")
        w.writeheader()
        w.writerows(sig_rows)
    print(md)
    print(f"报告已写入 {out_dir}/summary.{{md,csv}} 与 significance.csv")
    return rows, pairs
