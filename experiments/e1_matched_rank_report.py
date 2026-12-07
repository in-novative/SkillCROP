#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Aggregate E1 per-seed results into tab:matched-rank, the rank-difference
curve data, diagnostics, and Holm-corrected significance.

Reads results/e1/e1_{corpus}_seed{seed}.json written by e1_matched_rank.py.
No new evaluations are performed here — the test set was already evaluated
once per seed after configuration lock.

Usage:
  python -m experiments.e1_matched_rank_report --in-dir results/e1 --out-dir results/e1
"""

import argparse
import glob
import json
import os
import re
import numpy as np

from .e1_matched_rank import ALL_METRICS, holm_correct, sample_sd

TABLE_METRICS = ["MAP", "MRR@10", "R@1", "R@10", "R@50", "nDCG@10"]
PAIRED_METRICS = ["R@10", "R@1", "MAP", "MRR@10", "nDCG@10"]


def load_seed_summaries(in_dir):
    summaries = []
    pattern = re.compile(r"e1_(sra|skillret)_seed(\d+)\.json$")
    for path in sorted(glob.glob(os.path.join(in_dir, "e1_*_seed*.json"))):
        m = pattern.match(os.path.basename(path))
        if not m:
            continue
        with open(path, "r", encoding="utf-8") as f:
            summaries.append(json.load(f))
    return summaries


def _fmt_pm(mean, sd):
    return f"{mean*100:.2f} ± {sd*100:.2f}"


def build_matched_rank_table(summaries):
    """Table: corpus, estimator, K, local cap, requested final rank,
    measured numerical final rank, metrics mean ± SD over seeds."""
    # collect (corpus, estimator-label) -> per-seed metric values + metadata
    rows = {}
    for s in summaries:
        corpus = s["corpus"]
        sel = s["selection"]
        K, r_eq = sel["regional"]["K"], sel["equal_rank_used"]

        entries = [
            ("centering", "Centering only", "-", "-",
             s["test_metrics"].get("centering")),
            ("global_r%s" % r_eq, "Global-r (matched rank)", "-", r_eq,
             s["test_metrics"].get("global_r%s" % r_eq)),
            ("regional_K%s_r%s" % (K, r_eq), "Regional-r (selected K=%d)" % K,
             K, r_eq, s["test_metrics"].get("regional_K%s_r%s" % (K, r_eq))),
            ("regionalw_K%s_r%s" % (K, r_eq), "Regional-r weighted (secondary)",
             K, r_eq, s["test_metrics"].get("regionalw_K%s_r%s" % (K, r_eq))),
        ]
        if sel["ranks_differ"]:
            r_g = sel["global"]["r"]
            entries.append(("global_r%s" % r_g, "Global-r (dev-selected)", "-",
                            r_g, s["test_metrics"].get("global_r%s" % r_g)))
            if sel["regional"]["r"] != r_eq:
                entries.append(
                    ("regional_K%s_r%s" % (K, sel["regional"]["r"]),
                     "Regional-r (dev-selected rank)", K, sel["regional"]["r"],
                     s["test_metrics"].get(
                         "regional_K%s_r%s" % (K, sel["regional"]["r"]))))
        for key, label, K_val, r_val, metrics in entries:
            if metrics is None:
                continue
            row_key = (corpus, label)
            rec = rows.setdefault(row_key, {
                "corpus": corpus, "estimator": label, "K": K_val,
                "r": r_val, "values": {m: [] for m in TABLE_METRICS},
                "measured_rank": [], "r_local_cap": s["config"]["r_local_cap"],
                "seeds": [],
            })
            for m in TABLE_METRICS:
                row = rec["values"][m]
                if m in metrics:
                    row.append(float(metrics[m]))
            rec["seeds"].append(s["seed"])
            diag = s["diagnostics"].get("test_%s" % key)
            if diag is not None:
                rec["measured_rank"].append(int(diag.get("measured_rank", -1)))
    return rows


def render_table(rows):
    header = ("| corpus | estimator | K | R_local | requested r | measured r | "
              + " | ".join(f"{m} (mean ± SD, %)" for m in TABLE_METRICS)
              + " | n_seeds |")
    sep = "|" + "---|" * (6 + len(TABLE_METRICS) + 1)
    lines = [header, sep]
    for (corpus, label) in sorted(rows):
        rec = rows[(corpus, label)]
        measured = (str(int(np.median(rec["measured_rank"])))
                    if rec["measured_rank"] else "-")
        cells = []
        for m in TABLE_METRICS:
            vals = rec["values"][m]
            cells.append(_fmt_pm(float(np.mean(vals)), sample_sd(vals))
                         if vals else "-")
        lines.append("| {} | {} | {} | {} | {} | {} | {} | {} |".format(
            corpus, rec["estimator"], rec["K"], rec["r_local_cap"],
            rec["r"], measured, " | ".join(cells), len(rec["seeds"])))
    return "\n".join(lines)


def build_curve_data(summaries):
    """Metric difference (Regional-r - Global-r) over final rank with
    seed-level points, for the figure."""
    curve = {}
    for s in summaries:
        corpus = s["corpus"]
        K = s["selection"]["regional"]["K"]
        for r_str, methods in s["common_rank_curve"].items():
            if "global" not in methods or "regional" not in methods:
                continue
            rec = curve.setdefault(corpus, {}).setdefault(
                int(r_str), {"seeds": [], "diffs": {m: [] for m in PAIRED_METRICS}})
            rec["seeds"].append(s["seed"])
            for m in PAIRED_METRICS:
                rec["diffs"][m].append(
                    float(methods["regional"][m]) - float(methods["global"][m]))
    out = {}
    for corpus, per_rank in curve.items():
        out[corpus] = {
            str(r): {
                "seeds": rec["seeds"],
                **{m: {"seed_points": rec["diffs"][m],
                       "mean": float(np.mean(rec["diffs"][m])),
                       "sd": sample_sd(rec["diffs"][m])}
                   for m in PAIRED_METRICS},
            }
            for r, rec in sorted(per_rank.items())
        }
    return out


def build_significance(summaries):
    """Predeclared primary comparison: Regional-r vs Global-r at the matched
    final rank on the test set, per corpus.

    Per-seed paired bootstrap (10,000 resamples) was already computed at run
    time; this aggregates across split seeds (mean ± SD of the per-seed mean
    difference) and Holm-corrects the per-seed p-values within the family of
    primary comparisons (corpus × seed, primary metric R@10).
    """
    per_corpus = {}
    for s in summaries:
        corpus = s["corpus"]
        stats = s.get("paired_stats_regional_minus_global", {})
        for m, boot in stats.items():
            per_corpus.setdefault(corpus, {}).setdefault(m, []).append({
                "seed": s["seed"],
                "mean_delta": boot["mean_delta"],
                "ci_low": boot["ci_low"], "ci_high": boot["ci_high"],
                "p_two_sided": boot["p_two_sided"],
                "n_queries": boot["n_queries"],
            })

    results = {}
    pvals = {}
    for corpus, metrics in sorted(per_corpus.items()):
        results[corpus] = {}
        for m, boots in metrics.items():
            deltas = [b["mean_delta"] for b in boots]
            results[corpus][m] = {
                "per_seed": boots,
                "mean_delta_across_seeds": float(np.mean(deltas)),
                "sd_across_seeds": sample_sd(deltas),
                "all_seed_ci_exclude_zero": bool(all(
                    b["ci_low"] > 0 or b["ci_high"] < 0 for b in boots)),
            }
            if m == "R@10":  # primary metric of the predeclared comparison
                for b in boots:
                    pvals[f"{corpus}|seed{b['seed']}|{m}"] = b["p_two_sided"]
    adjusted = holm_correct(pvals) if pvals else {}
    return results, adjusted


def build_diagnostics_summary(summaries):
    diag_rows = []
    for s in summaries:
        corpus, seed = s["corpus"], s["seed"]
        K = s["selection"]["regional"]["K"]
        r_eq = s["selection"]["equal_rank_used"]
        key = f"test_regional_K{K}_r{r_eq}"
        d = s["diagnostics"].get(key, {})
        g = s["diagnostics"].get(f"test_global_r{r_eq}", {})
        timings = d.get("timings", {})
        diag_rows.append({
            "corpus": corpus, "seed": seed, "K": K, "r": r_eq,
            "n_valid_clusters": d.get("n_valid_clusters"),
            "skipped_clusters": d.get("skipped_clusters"),
            "collected_columns": d.get("collected_columns"),
            "union_singular_values": d.get("union_singular_values"),
            "projection_trace_regional": (
                float(sum(x for x in (d.get("union_singular_values") or [])[:r_eq]))
                if d.get("union_singular_values") is not None else None),
            "cluster_sizes": [
                {"cluster": c["cluster"], "n_train": c.get("n_train"),
                 "local_rank": c.get("local_rank"),
                 "captured_energy_ratio": c.get("captured_energy_ratio")}
                for c in d.get("cluster_details", [])],
            "global_top_eigenvalues": g.get("top_eigenvalues"),
            "global_numerical_rank": g.get("numerical_rank"),
            "calibration_seconds": (s["runtime"].get("residuals", {})
                                    .get("wall_seconds")),
            "index_build_seconds": timings.get("index_build_seconds"),
            "query_latency_seconds": (
                (timings.get("query_project_seconds", 0.0) or 0.0)
                + (timings.get("query_retrieval_seconds", 0.0) or 0.0)),
        })
    return diag_rows


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--in-dir", default="results/e1")
    parser.add_argument("--out-dir", default="results/e1")
    args = parser.parse_args()

    summaries = load_seed_summaries(args.in_dir)
    if not summaries:
        raise SystemExit(f"no e1_*_seed*.json summaries found in {args.in_dir}")
    print(f"loaded {len(summaries)} seed summaries: "
          f"{sorted((s['corpus'], s['seed']) for s in summaries)}")

    table_rows = build_matched_rank_table(summaries)
    table_md = render_table(table_rows)
    curve = build_curve_data(summaries)
    significance, adjusted_p = build_significance(summaries)
    diagnostics = build_diagnostics_summary(summaries)

    # allowed-claim gate: primary metric R@10, Regional - Global, per corpus.
    # The manuscript may claim a regional gain only if every split seed's
    # paired CI excludes zero AND the Holm-adjusted per-seed p < 0.05.
    claims = {}
    for corpus in sorted(significance):
        entry = significance[corpus].get("R@10")
        if entry is None:
            continue
        adj_ps = [adjusted_p.get(f"{corpus}|seed{b['seed']}|R@10")
                  for b in entry["per_seed"]]
        significant = bool(entry["all_seed_ci_exclude_zero"]
                           and all(p is not None and p < 0.05 for p in adj_ps))
        claims[corpus] = {
            "mean_delta_across_seeds": entry["mean_delta_across_seeds"],
            "sd_across_seeds": entry["sd_across_seeds"],
            "per_seed": entry["per_seed"],
            "holm_adjusted_p": dict(zip(
                [b["seed"] for b in entry["per_seed"]], adj_ps)),
            "ci_excludes_zero_after_correction": significant,
            "allowed_claim": (
                "regional estimation improves retrieval at matched final rank"
                if significant else
                "the observed gain is not isolated from rank budget"),
        }

    report = {
        "n_summaries": len(summaries),
        "seeds": sorted({s["seed"] for s in summaries}),
        "matched_rank_table": table_md,
        "curve_data": curve,
        "significance": significance,
        "holm_adjusted_p": adjusted_p,
        "allowed_claim_gate": claims,
        "diagnostics": diagnostics,
    }
    os.makedirs(args.out_dir, exist_ok=True)
    out_path = os.path.join(args.out_dir, "e1_report.json")
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2, ensure_ascii=False)

    out_md = os.path.join(args.out_dir, "e1_matched_rank_table.md")
    with open(out_md, "w", encoding="utf-8") as f:
        f.write("# E1: Fixed-final-rank global vs regional projection "
                "(tab:matched-rank)\n\n")
        f.write(table_md + "\n\n## Significance (Regional − Global at matched "
                "rank, pooled paired bootstrap, Holm-corrected)\n\n")
        for corpus, claim in claims.items():
            f.write(f"- **{corpus}** (R@10, Regional − Global): "
                    f"Δ={claim['mean_delta_across_seeds']*100:+.2f}% "
                    f"± {claim['sd_across_seeds']*100:.2f} (mean ± SD over "
                    f"{len(claim['per_seed'])} seeds); "
                    f"gate={'PASS' if claim['ci_excludes_zero_after_correction'] else 'FAIL'} "
                    f"→ {claim['allowed_claim']}\n")
            for b, p in zip(claim["per_seed"],
                            claim["holm_adjusted_p"].values()):
                f.write(f"  - seed {b['seed']}: Δ={b['mean_delta']*100:+.2f}%, "
                        f"95% CI [{b['ci_low']*100:+.2f}, "
                        f"{b['ci_high']*100:+.2f}]%, Holm p={p:.4f}\n")
    print(f"report → {out_path}\ntable → {out_md}")
    print("\n" + table_md)


if __name__ == "__main__":
    main()
