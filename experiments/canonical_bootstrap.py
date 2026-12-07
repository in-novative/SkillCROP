#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
E3: canonical paired bootstrap significance tests.

Reads per-query records from the canonical result JSONs (single-stage and
two-stage rerank) and computes paired bootstrap 95% CIs and p-values for:

  SkillDOC vs {Raw, Centering, ABTT, Whitening, Dense PRF}
  SkillDOC + rerank vs Raw + rerank
  SkillDOC vs strongest legal offline baseline (detected automatically)

for metrics: R@1, R@10, R@50, MAP, MRR@10, nDCG@10; reported BOTH overall
and macro-domain (bootstrap resamples queries within each domain, then
averages the domain means, mirroring the macro-domain metric definition).

Resampling unit: query (paired). n_boot = 10000, seed = 0.

Usage:
  python -m experiments.canonical_bootstrap --dataset sra
  python -m experiments.canonical_bootstrap --dataset skillret
"""

import argparse
import json
import os

import numpy as np

N_BOOT = 10000
METRICS = ["R@1", "R@10", "R@50", "MAP", "MRR@10", "nDCG@10"]
OFFLINE_BASELINES = ["Raw", "Centering", "ABTT", "Whitening"]

FILES = {
    "sra": {
        "main": "results/canonical_sra.json",
        "rerank": "results/canonical_sra_rerank.json",
        "extra": "results/canonical_sra_bm25.json",
        "output": "results/canonical_sra_bootstrap.json",
    },
    "skillret": {
        "main": "results/canonical_skillret.json",
        "rerank": "results/canonical_skillret_rerank.json",
        "extra": "results/canonical_skillret_bm25.json",
        "output": "results/canonical_skillret_bootstrap.json",
    },
}


def aligned_records(per_query, method_a, method_b):
    """Return per-query (dataset, metric -> value) aligned by query_id."""
    by_id_a = {r["query_id"]: r for r in per_query[method_a]}
    by_id_b = {r["query_id"]: r for r in per_query[method_b]}
    common = [q for q in by_id_a if q in by_id_b]
    rows = []
    for q in common:
        ra, rb = by_id_a[q], by_id_b[q]
        rows.append((ra["dataset"],
                     {m: ra["metrics"][m] for m in METRICS},
                     {m: rb["metrics"][m] for m in METRICS}))
    return rows


def paired_bootstrap(rows, metric, n_boot=N_BOOT, seed=0):
    """Overall + macro-domain paired bootstrap for mean(a - b) on metric."""
    rng = np.random.RandomState(seed)
    ds = np.array([r[0] for r in rows])
    da = np.array([r[1][metric] for r in rows])
    db = np.array([r[2][metric] for r in rows])
    n = len(rows)
    domains = sorted(set(ds.tolist()))

    idx = rng.randint(0, n, size=(n_boot, n))

    def overall_and_macro(sel):
        # sel: boolean mask over rows
        diff = da[sel] - db[sel]
        out = {"mean_diff": float(diff.mean()) if len(diff) else 0.0,
               "n": int(sel.sum())}
        macro = []
        for d in domains:
            dm = sel & (ds == d)
            if dm.sum():
                macro.append((da[dm] - db[dm]).mean())
        out["macro_mean_diff"] = float(np.mean(macro)) if macro else 0.0
        return out

    point = overall_and_macro(np.ones(n, dtype=bool))
    diffs = da[idx] - db[idx]                       # (n_boot, n)
    means = diffs.mean(axis=1)
    macro_means = []
    for b in range(n_boot):
        sel = idx[b]
        per_dom = []
        for d in domains:
            m = sel[ds[sel] == d]
            if len(m):
                per_dom.append((da[m] - db[m]).mean())
        macro_means.append(np.mean(per_dom))
    macro_means = np.array(macro_means)

    def ci_and_p(x):
        lo, hi = np.percentile(x, [2.5, 97.5])
        p = 2 * min((x <= 0).mean(), (x >= 0).mean())
        return [float(lo), float(hi)], float(max(p, 1.0 / n_boot))

    ci_o, p_o = ci_and_p(means)
    ci_m, p_m = ci_and_p(macro_means)
    return {
        "overall": {"mean_diff": point["mean_diff"], "ci95": ci_o,
                    "p_value": p_o, "n": point["n"]},
        "macro_domain": {"mean_diff": point["macro_mean_diff"], "ci95": ci_m,
                         "p_value": p_m},
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", choices=list(FILES), required=True)
    args = parser.parse_args()
    f = FILES[args.dataset]

    with open(f["main"]) as fh:
        main_data = json.load(fh)
    per_query = main_data["per_query"]
    methods = list(per_query.keys())

    comparisons = [(f"SkillDOC vs {b}", "SkillDOC", b)
                   for b in OFFLINE_BASELINES if b in methods]
    comparisons.append(("SkillDOC vs Dense PRF", "SkillDOC", "Dense PRF"))

    # strongest legal offline baseline by overall R@10
    offline_scores = {b: main_data["test_results"][b]["metrics"]["R@10"]
                      for b in OFFLINE_BASELINES if b in methods}
    strongest = max(offline_scores, key=offline_scores.get)
    if strongest != "Raw":
        comparisons.append((f"SkillDOC vs strongest offline ({strongest})",
                            "SkillDOC", strongest))

    out = {"dataset": args.dataset, "n_boot": N_BOOT, "seed": 0,
           "metric_list": METRICS, "strongest_offline": strongest,
           "comparisons": {}}
    for name, a, b in comparisons:
        rows = aligned_records(per_query, a, b)
        comp = {}
        for metric in METRICS:
            comp[metric] = paired_bootstrap(rows, metric)
        out["comparisons"][name] = comp
        m10 = comp["R@10"]["overall"]
        mm = comp["R@10"]["macro_domain"]
        print(f"{name:<48} dR@10={m10['mean_diff']*100:+6.2f}pp "
              f"CI95=[{m10['ci95'][0]*100:+6.2f},{m10['ci95'][1]*100:+6.2f}] "
              f"p={m10['p_value']:.4f} | macro "
              f"{mm['mean_diff']*100:+6.2f}pp p={mm['p_value']:.4f}")

    # two-stage comparison
    if os.path.exists(f["rerank"]):
        with open(f["rerank"]) as fh:
            rk = json.load(fh)
        rk_methods = rk["test_results"]
        pq_rk = {name: r["per_query"] for name, r in rk_methods.items()
                 if r.get("per_query")}
        if "SkillDOC + rerank" in pq_rk and "Raw + rerank" in pq_rk:
            rows = aligned_records(pq_rk, "SkillDOC + rerank",
                                   "Raw + rerank")
            comp = {}
            for metric in METRICS:
                comp[metric] = paired_bootstrap(rows, metric)
            out["comparisons"]["SkillDOC+rerank vs Raw+rerank"] = comp
            m10 = comp["R@10"]["overall"]
            print(f"{'SkillDOC+rerank vs Raw+rerank':<48} "
                  f"dR@10={m10['mean_diff']*100:+6.2f}pp "
                  f"CI95=[{m10['ci95'][0]*100:+6.2f},"
                  f"{m10['ci95'][1]*100:+6.2f}] p={m10['p_value']:.4f}")

    with open(f["output"], "w") as fh:
        json.dump(out, fh, indent=1)
    print(f"\nSaved to {f['output']}")


if __name__ == "__main__":
    main()
