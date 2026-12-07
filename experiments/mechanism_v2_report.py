#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""机制实验 v2 权威汇总（唯一数据链）。

数据链（requirement 6）：
  run-level JSON / per-query NPZ（mechanism_v2_corruption.py 产出）
      → corruption_summary.json（本脚本，含全部溯源 manifest）
      → figure_data.csv（Figure 2 曲线数据）
      → summary.md（人读汇总 + 手稿数值）
  旧的 results/mechanism/{summary.md, curves.md, corruption_summary.json,
  mechanism_experiments_full_data.md} 一律废弃。

统计口径：
  - 曲线 Δ：seed 均值逐查询数组 vs ρ=0 基线的 paired percentile bootstrap
    （n_boot=10000, seed=42），主口径；跨 seed CI 并集另报；
  - σ：样本标准差 ddof=1；
  - 查询顺序校验：所有 run 的 query_id 数组必须完全一致，否则报错退出；
  - 谱检验：直接引用 spectrum_null.json（dataset-level 置换零分布 + 加一校正 p）。

用法：
  python3 -m experiments.mechanism_v2_report --dataset sra
  python3 -m experiments.mechanism_v2_report --dataset all   # 追加合并 figure2_data.csv
"""
import argparse
import csv
import hashlib
import importlib.util
import json
import os
from datetime import datetime, timezone, timedelta

import numpy as np

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT_BASE = os.path.join(REPO, "results", "mechanism_v2")
RHOS = [0.0, 0.25, 0.50, 0.75, 1.00]
SEEDS = [0, 1, 2, 3, 4]
RANKS = [1, 2, 3, 5]
CSEEDS = [42, 0, 1, 2, 7]
METRICS = ["R@10", "MAP", "MRR@10", "nDCG@10"]
PERQ_OF = {"R@10": "recall_at_10", "MAP": "average_precision",
           "MRR@10": "reciprocal_rank_at_10", "nDCG@10": "ndcg_at_10",
           "R@1": "recall_at_1", "R@50": "recall_at_50"}


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def self_sha256():
    return sha256_file(os.path.abspath(__file__))


def load_cp():
    spec = importlib.util.spec_from_file_location(
        "calibration_pipeline", os.path.join(REPO, "calibration_pipeline.py"))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def boot(cp, a, b):
    """paired bootstrap（A−B），返回 (mean_delta, ci_low, ci_high, p)。"""
    r = cp.paired_bootstrap_ci(np.asarray(a, dtype=np.float64),
                               np.asarray(b, dtype=np.float64))
    return (r["mean_delta"], r["ci_low"], r["ci_high"], r["p_two_sided"])


def fmt_ci(lo, hi, scale=100.0):
    return f"[{100*lo if scale==100.0 else lo:+.2f},{100*hi if scale==100.0 else hi:+.2f}]"


def load_run(corruption_dir, key):
    with open(os.path.join(corruption_dir, f"{key}.json")) as f:
        payload = json.load(f)
    with np.load(os.path.join(corruption_dir, f"{key}_perq.npz"),
                 allow_pickle=False) as z:
        arrs = {k: z[k] for k in z.files}
    return payload, arrs


def build_dataset(ds, cp):
    ds_dir = os.path.join(OUT_BASE, ds)
    corruption_dir = os.path.join(ds_dir, "corruption")
    with open(os.path.join(ds_dir, "meta.json")) as f:
        meta = json.load(f)
    with open(os.path.join(ds_dir, "precheck.json")) as f:
        precheck = json.load(f)

    # ---- 收集全部 run + 查询顺序校验 ----
    keys = ["raw", "centering"]
    for rho in RHOS:
        seeds = [0] if rho == 0.0 else SEEDS
        for s in seeds:
            keys.append(f"within_rho{int(rho*100):03d}_seed{s}")
    for rho in RHOS[1:]:
        for s in SEEDS:
            keys.append(f"global_rho{int(rho*100):03d}_seed{s}")
    for r in RANKS:
        keys += [f"rank{r}_pseudo", f"rank{r}_gold"]
        keys += [f"rank{r}_perm_seed{s}" for s in SEEDS]
    for cs in CSEEDS:
        keys.append(f"cseed{cs}_rho000_seed0")
        keys += [f"cseed{cs}_rho100_seed{s}" for s in SEEDS]

    runs, ref_qids = {}, None
    for key in keys:
        try:
            payload, arrs = load_run(corruption_dir, key)
        except FileNotFoundError:
            raise SystemExit(f"[{ds}] 缺少 run: {key}；请先运行 "
                             f"mechanism_v2_corruption.py --dataset {ds}")
        qids = arrs["query_id"].tolist()
        if ref_qids is None:
            ref_qids = qids
        elif qids != ref_qids:
            raise SystemExit(f"[{ds}] run {key} 查询顺序与基线不一致")
        runs[key] = (payload, arrs)
    n_eval = len(ref_qids)
    domains = runs["raw"][1]["domain_id"]

    # ---- 溯源 manifest ----
    manifest = []
    for root, _, files in os.walk(ds_dir):
        for fn in sorted(files):
            if fn.endswith((".json", ".npz")) and "summary" not in fn \
                    and "figure_data" not in fn:
                p = os.path.join(root, fn)
                manifest.append(dict(
                    file=os.path.relpath(p, REPO),
                    sha256=sha256_file(p), bytes=os.path.getsize(p)))
    prov = dict(
        generated_at=datetime.now(timezone(timedelta(hours=8))).isoformat(),
        dataset=ds, n_eval_queries=n_eval,
        query_order_verified=True,
        source_files=len(manifest),
        split=meta["split"], embeddings=meta["embeddings"],
        method=meta["method"], seeds=meta["seeds"],
        stats_conventions=dict(
            meta["stats_conventions"],
            report_script_sha256=self_sha256(),
            corruption_script_sha256=meta.get("script_sha256"),
            manifest_note=("manifest 逐文件 sha256 见 provenance.manifest；"
                           "run_inventory 见 meta.json")),
        manifest=manifest)

    def arr(key, metric):
        return runs[key][1][PERQ_OF[metric]]

    def seedmean(keys_, metric):
        return np.mean([arr(k, metric) for k in keys_], axis=0)

    # ---- 阶梯分解（requirement 4）----
    ladder_keys = [("raw", "Raw dense"),
                   ("centering", "Centering only"),
                   (None, "Within-cluster perm ρ=1"),
                   ("within_rho000_seed0", "Pseudo top-1 ρ=0")]
    w100 = [f"within_rho100_seed{s}" for s in SEEDS]
    ladder, prev = [], None
    for key, name in ladder_keys:
        cur = {m: (arr(key, m) if key else seedmean(w100, m))
               for m in ["R@10", "MAP"]}
        entry = dict(setting=name,
                     metrics={m: round(float(v.mean()), 4)
                              for m, v in cur.items()})
        if prev is not None:
            entry["delta_vs_prev"] = {}
            for m in ["R@10", "MAP"]:
                d, lo, hi, p = boot(cp, cur[m], prev[m])
                entry["delta_vs_prev"][m] = dict(
                    mean_pp=round(100 * d, 2),
                    ci95_pp=[round(100 * lo, 2), round(100 * hi, 2)],
                    p=round(p, 4))
        ladder.append(entry)
        prev = cur

    # ---- 曲线（within / global）----
    def curve(prefix):
        rows = []
        for rho in RHOS:
            seeds = [0] if rho == 0.0 else SEEDS
            ks = [f"{prefix}_rho{int(rho*100):03d}_seed{s}"
                  for s in seeds] if prefix == "within" or rho == 0.0 else \
                 [f"global_rho{int(rho*100):03d}_seed{s}" for s in seeds]
            if prefix == "global" and rho == 0.0:
                ks = ["within_rho000_seed0"]  # global 曲线共享 ρ=0 起点
            row = dict(
                rho=rho,
                eff_chg=round(float(np.mean(
                    [runs[k][0]["effective_change_rate"] for k in ks])), 4),
                n_seeds=len(ks),
                metrics={}, mechanism={})
            mech_keys = ["overlap", "angle_deg", "energy_ratio"]
            for mk in mech_keys:
                vals = [runs[k][0]["mechanism_weighted"][mk]
                        for k in ks if "mechanism_weighted" in runs[k][0]]
                if vals:
                    row["mechanism"][mk] = round(float(np.mean(vals)), 4)
            for m in METRICS:
                per_seed = [arr(k, m) for k in ks]
                base_m = arr("within_rho000_seed0", m)  # 两曲线共享 ρ=0 起点
                mean = float(np.mean([v.mean() for v in per_seed]))
                std = float(np.std([v.mean() for v in per_seed], ddof=1)) \
                    if len(ks) > 1 else 0.0
                entry = dict(mean=round(mean, 4), std=round(std, 4))
                if rho > 0.0:
                    d, lo, hi, p = boot(cp, np.mean(per_seed, axis=0), base_m)
                    cis = [boot(cp, v, base_m) for v in per_seed]
                    entry.update(
                        delta_vs_rho0_pp=round(100 * d, 2),
                        ci95_pp=[round(100 * lo, 2), round(100 * hi, 2)],
                        union_ci95_pp=[round(100 * min(c[1] for c in cis), 2),
                                       round(100 * max(c[2] for c in cis), 2)],
                        p=round(p, 4))
                row["metrics"][m] = entry
            rows.append(row)
        return rows

    within_curve, global_curve = curve("within"), curve("global")

    # ---- common-rank（requirement 8）----
    common_rank = []
    for r in RANKS:
        pk, gk = f"rank{r}_pseudo", f"rank{r}_gold"
        permk = [f"rank{r}_perm_seed{s}" for s in SEEDS]
        entry = dict(rank=r)
        for m in ["R@10", "MAP"]:
            pseudo_v, gold_v = arr(pk, m), arr(gk, m)
            perm_means = [float(arr(k, m).mean()) for k in permk]
            d, lo, hi, p = boot(cp, np.mean([arr(k, m) for k in permk], 0),
                               pseudo_v)
            dg, log_, hig, pg = boot(cp, gold_v, pseudo_v)
            entry[m] = dict(
                pseudo=round(float(pseudo_v.mean()), 4),
                perm_mean=round(float(np.mean(perm_means)), 4),
                perm_std=round(float(np.std(perm_means, ddof=1)), 4),
                perm_delta_vs_pseudo_pp=round(100 * d, 2),
                perm_ci95_pp=[round(100 * lo, 2), round(100 * hi, 2)],
                perm_p=round(p, 4),
                gold=round(float(gold_v.mean()), 4),
                gold_delta_vs_pseudo_pp=round(100 * dg, 2),
                gold_ci95_pp=[round(100 * log_, 2), round(100 * hig, 2)],
                gold_p=round(pg, 4))
        common_rank.append(entry)

    # ---- 聚类 seed 端点（requirement 9）----
    cluster_seed = []
    for cs in CSEEDS:
        k0 = f"cseed{cs}_rho000_seed0"
        k1s = [f"cseed{cs}_rho100_seed{s}" for s in SEEDS]
        entry = dict(cluster_seed=cs)
        for m in ["R@10", "MAP"]:
            v0 = arr(k0, m)
            v1m = np.mean([arr(k, m) for k in k1s], axis=0)
            m1s = [float(arr(k, m).mean()) for k in k1s]
            d, lo, hi, p = boot(cp, v0, v1m)
            entry[m] = dict(
                rho0=round(float(v0.mean()), 4),
                rho1_mean=round(float(np.mean(m1s)), 4),
                rho1_std=round(float(np.std(m1s, ddof=1)), 4),
                endpoint_drop_pp=round(100 * d, 2),
                ci95_pp=[round(100 * lo, 2), round(100 * hi, 2)],
                p=round(p, 4))
        cluster_seed.append(entry)

    # ---- macro-domain（requirement 3：分域 paired bootstrap）----
    macro_domain = []
    v0 = arr("within_rho000_seed0", "R@10")
    v1 = np.mean([arr(f"within_rho100_seed{s}", "R@10") for s in SEEDS], 0)
    for dom in sorted(set(domains.tolist())):
        mask = domains == dom
        d, lo, hi, p = boot(cp, v0[mask], v1[mask])
        macro_domain.append(dict(
            domain=dom, n=int(mask.sum()),
            rho0=round(float(v0[mask].mean()), 4),
            rho1=round(float(v1[mask].mean()), 4),
            delta_pp=round(100 * d, 2),
            ci95_pp=[round(100 * lo, 2), round(100 * hi, 2)],
            p=round(p, 4)))

    # ---- 谱（requirement 2/7，直接引用 spectrum_null.json）----
    with open(os.path.join(ds_dir, "spectrum", "spectrum_null.json")) as f:
        spectrum = json.load(f)
    spectrum_summary = dict(
        n_perm=spectrum["n_perm"], method_rank=spectrum["method_rank"],
        dataset_level=spectrum["dataset_level"])

    summary = dict(
        provenance=prov, precheck=precheck, ladder=ladder,
        within_curve=within_curve, global_curve=global_curve,
        common_rank=common_rank, cluster_seed_endpoints=cluster_seed,
        macro_domain=macro_domain, spectrum=spectrum_summary)

    # ---- corruption_summary.json ----
    with open(os.path.join(corruption_dir, "corruption_summary.json"), "w") as f:
        json.dump(summary, f, ensure_ascii=False, indent=1)

    # ---- figure_data.csv（Figure 2 曲线数据）----
    fig_rows = []
    for matching, rows in [("within", within_curve), ("global", global_curve)]:
        for row in rows:
            for m in METRICS:
                e = row["metrics"][m]
                fig_rows.append(dict(
                    dataset=ds, matching=matching, rho=row["rho"],
                    eff_chg=row["eff_chg"], metric=m, n_seeds=row["n_seeds"],
                    mean=e["mean"], std=e.get("std", 0.0),
                    delta_vs_rho0_pp=e.get("delta_vs_rho0_pp", ""),
                    ci95_low_pp=e.get("ci95_pp", ["", ""])[0],
                    ci95_high_pp=e.get("ci95_pp", ["", ""])[1],
                    overlap=row["mechanism"].get("overlap", ""),
                    angle_deg=row["mechanism"].get("angle_deg", ""),
                    energy_ratio=row["mechanism"].get("energy_ratio", "")))
    for key, name in [("raw", "raw"), ("centering", "centering")]:
        for m in METRICS:
            fig_rows.append(dict(
                dataset=ds, matching="baseline", rho="", eff_chg=0.0,
                metric=m, n_seeds=1,
                mean=round(float(arr(key, m).mean()), 4), std=0.0,
                delta_vs_rho0_pp="", ci95_low_pp="", ci95_high_pp="",
                overlap="", angle_deg="", energy_ratio=""))
    fig_path = os.path.join(corruption_dir, "figure_data.csv")
    with open(fig_path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(fig_rows[0].keys()))
        w.writeheader()
        w.writerows(fig_rows)

    # ---- summary.md ----
    md = render_markdown(ds, summary)
    with open(os.path.join(ds_dir, "summary.md"), "w") as f:
        f.write(md)
    return fig_rows


def render_markdown(ds, s):
    prov = s["provenance"]
    L = [f"# 机制实验 v2 权威汇总（{ds}，canonical 协议）\n"]
    L.append(f"- 生成时间：{prov['generated_at']}（report 脚本 "
             f"`{prov['stats_conventions']['report_script_sha256'][:12]}…`；"
             f"run 生成脚本 `{str(prov['stats_conventions']['corruption_script_sha256'])[:12]}…`）")
    L.append(f"- 数据链：run JSON/NPZ（{prov['source_files']} 个源文件，"
             f"逐文件 sha256 见 corruption_summary.json → provenance.manifest）"
             f"→ corruption_summary.json → figure_data.csv → 本文件")
    L.append(f"- split：`{prov['split']['path']}`（sha256 `{prov['split']['sha256'][:12]}…`，"
             f"train/dev/test = {prov['split']['n_train']}/{prov['split']['n_dev']}"
             f"/{prov['split']['n_test']}）；K={prov['method']['K']}，"
             f"R={prov['method']['R']}；评测查询 {prov['n_eval_queries']} 条，"
             f"全 run 查询顺序一致 ✓")
    L.append(f"- 统计口径：σ ddof=1；Δ 的 95% CI = paired percentile bootstrap "
             f"(n_boot=10000, seed=42)；谱检验 p = (1+#(T_b≥T_obs))/(B+1)\n")

    L.append("## 1. 预检：pseudo top-1 集中度\n")
    L.append("| cluster | n_train | unique | unique% | 众数% | gold残差样本 |")
    L.append("|---|---|---|---|---|---|")
    for e in s["precheck"]:
        L.append(f"| {e['c']} | {e['n_train']} | {e['unique_pseudo']} | "
                 f"{e['unique_share']*100:.1f}% | {e['mode_share']*100:.1f}% | "
                 f"{e['gold_residual_samples']} |")

    L.append("\n## 2. 收益分解阶梯（同 split、同 test 查询）\n")
    L.append("| 设置 | R@10 | MAP | ΔR@10 (pp, 95% CI) | ΔMAP (pp, 95% CI) |")
    L.append("|---|---|---|---|---|")
    for i, e in enumerate(s["ladder"]):
        m = e["metrics"]
        if "delta_vs_prev" in e:
            d = e["delta_vs_prev"]
            L.append(f"| {e['setting']} | {m['R@10']:.4f} | {m['MAP']:.4f} | "
                     f"{d['R@10']['mean_pp']:+.2f} {d['R@10']['ci95_pp']} | "
                     f"{d['MAP']['mean_pp']:+.2f} {d['MAP']['ci95_pp']} |")
        else:
            L.append(f"| {e['setting']} | {m['R@10']:.4f} | {m['MAP']:.4f} | — | — |")

    for title, rows in [("3. within-cluster 破坏曲线", s["within_curve"]),
                        ("4. global random matching 曲线", s["global_curve"])]:
        L.append(f"\n## {title}\n")
        L.append("| ρ | 有效改变率 | R@10 | MAP | MRR@10 | nDCG@10 | "
                 "ΔR@10 pp [CI] | ΔMAP pp [CI] | overlap | angle° |")
        L.append("|---|---|---|---|---|---|---|---|---|---|")
        base = rows[0]
        for e in rows:
            m = e["metrics"]
            r10, mp = m["R@10"], m["MAP"]
            def _d(x):
                return (f"{x['delta_vs_rho0_pp']:+.2f} [{x['ci95_pp'][0]:+.2f},"
                        f"{x['ci95_pp'][1]:+.2f}]") if "delta_vs_rho0_pp" in x \
                    and e["rho"] > 0 else "—"
            def _ms(x):
                return f"{x['mean']:.4f}±{x['std']:.4f}" if x["std"] else f"{x['mean']:.4f}"
            mech = e["mechanism"]
            L.append(f"| {e['rho']:.2f} | {e['eff_chg']:.2f} | {_ms(r10)} | "
                     f"{_ms(mp)} | {_ms(m['MRR@10'])} | {_ms(m['nDCG@10'])} | "
                     f"{_d(r10)} | {_d(mp)} | {mech.get('overlap','—')} | "
                     f"{mech.get('angle_deg','—')} |")
        rho1 = rows[-1]["metrics"]
        drops = []
        for mname in METRICS:
            e = rho1[mname]
            if "delta_vs_rho0_pp" in e:
                sig = "显著" if (e["ci95_pp"][0] > 0 or e["ci95_pp"][1] < 0) else "不显著"
                drops.append(f"{mname} {e['delta_vs_rho0_pp']:+.2f}pp "
                             f"{e['ci95_pp']}（{sig}）")
        L.append("\nρ=1 相对 ρ=0 的下降：" + "；".join(drops))

    L.append(f"\n## 5. common-rank 检索（R∈{RANKS}）\n")
    L.append("| R | Pseudo R@10 | Perm R@10 | Δ pp [CI] | Gold R@10 | "
             "Gold−Pseudo pp [CI] | Pseudo MAP | Perm MAP |")
    L.append("|---|---|---|---|---|---|---|---|")
    for e in s["common_rank"]:
        r10, mp = e["R@10"], e["MAP"]
        L.append(f"| {e['rank']} | {r10['pseudo']:.4f} | "
                 f"{r10['perm_mean']:.4f}±{r10['perm_std']:.4f} | "
                 f"{r10['perm_delta_vs_pseudo_pp']:+.2f} {r10['perm_ci95_pp']} | "
                 f"{r10['gold']:.4f} | {r10['gold_delta_vs_pseudo_pp']:+.2f} "
                 f"{r10['gold_ci95_pp']} | {mp['pseudo']:.4f} | "
                 f"{mp['perm_mean']:.4f} |")

    L.append(f"\n## 6. 聚类 seed 端点验证（ρ∈{{0,1}}，cluster seed∈{CSEEDS}）\n")
    L.append("| cluster seed | ρ=0 R@10 | ρ=1 R@10 (mean±σ) | 端点差 pp [CI] | "
             "ρ=0 MAP | 端点差 MAP pp [CI] |")
    L.append("|---|---|---|---|---|---|")
    for e in s["cluster_seed_endpoints"]:
        r10, mp = e["R@10"], e["MAP"]
        L.append(f"| {e['cluster_seed']} | {r10['rho0']:.4f} | "
                 f"{r10['rho1_mean']:.4f}±{r10['rho1_std']:.4f} | "
                 f"{r10['endpoint_drop_pp']:+.2f} {r10['ci95_pp']} | "
                 f"{mp['rho0']:.4f} | {mp['endpoint_drop_pp']:+.2f} {mp['ci95_pp']} |")

    L.append("\n## 7. macro-domain R@10（within ρ=0 vs ρ=1）\n")
    L.append("| domain | n | ρ=0 | ρ=1 | Δ pp [CI] |")
    L.append("|---|---|---|---|---|")
    for e in s["macro_domain"]:
        L.append(f"| {e['domain']} | {e['n']} | {e['rho0']:.4f} | "
                 f"{e['rho1']:.4f} | {e['delta_pp']:+.2f} {e['ci95_pp']} |")

    sp = s["spectrum"]
    dl = sp["dataset_level"]
    L.append(f"\n## 8. 残差谱 dataset-level 零假设（B={sp['n_perm']}，"
             f"方法 R={sp['method_rank']}）\n")
    L.append("| 指标 | real | null mean | Δ | p (加一校正) | z |")
    L.append("|---|---|---|---|---|---|")
    for m in ["E1", f"ER(rank={sp['method_rank']})", "E_top2", "GR"]:
        e = dl[m]
        L.append(f"| {m} | {e['real']:.4f} | {e['null_mean']:.4f} | "
                 f"{e['obs_minus_null']:+.4f} | {e['empirical_p_plus_one']} | "
                 f"{e['standardized']:+.1f} |")
    L.append("\n统一 rank（累计能量占比，real | p）：")
    L.append(" / ".join(
        f"E{k}={dl['unified_rank'][f'E{k}']['real']:.4f}"
        f"(p={dl['unified_rank'][f'E{k}']['empirical_p_plus_one']})"
        for k in [1, 2, 3, 5]))
    L.append("\n逐方向能量（real | ΔvsNull | p）：")
    L.append(" / ".join(
        f"e{j}={dl['per_direction'][f'e{j}']['real']:.4f}"
        f"(Δ{dl['per_direction'][f'e{j}']['obs_minus_null']:+.4f},"
        f"p={dl['per_direction'][f'e{j}']['empirical_p_plus_one']})"
        for j in range(1, 6)))
    L.append("")
    return "\n".join(L)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", choices=["sra", "skillret", "all"],
                    required=True)
    args = ap.parse_args()
    cp = load_cp()
    dss = ["sra", "skillret"] if args.dataset == "all" else [args.dataset]
    all_rows = []
    for ds in dss:
        rows = build_dataset(ds, cp)
        all_rows.extend(rows)
        print(f"[{ds}] corruption_summary.json + figure_data.csv + summary.md 已生成")
    if args.dataset == "all":
        fig_path = os.path.join(OUT_BASE, "figure2_data.csv")
        with open(fig_path, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(all_rows[0].keys()))
            w.writeheader()
            w.writerows(all_rows)
        print(f"合并 Figure 2 数据: {fig_path}")


if __name__ == "__main__":
    main()
