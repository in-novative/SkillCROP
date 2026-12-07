#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Aggregate E1b hybrid-budget results: table, g-curve, Holm-corrected
significance, and claim gates.

Reads results/e1b/e1b_{corpus}_seed{seed}.json written by
e1b_hybrid_budget.py. No new evaluations are performed here.

Predeclared comparisons (primary metric R@10):
  primary   : dev-selected Hybrid vs Global at the same final rank
  secondary : dev-selected Hybrid vs Regional at the same (K, r)
Holm family = {primary, secondary} x corpus x seed.

Usage:
  python -m experiments.e1b_hybrid_report --in-dir results/e1b --out-dir results/e1b
"""

import argparse
import glob
import json
import os
import re
import numpy as np

from .e1_matched_rank import holm_correct, sample_sd

TABLE_METRICS = ["MAP", "MRR@10", "R@1", "R@10", "R@50", "nDCG@10"]


def load_seed_summaries(in_dir):
    summaries = []
    pattern = re.compile(r"e1b_(sra|skillret)_seed(\d+)\.json$")
    for path in sorted(glob.glob(os.path.join(in_dir, "e1b_*_seed*.json"))):
        m = pattern.match(os.path.basename(path))
        if not m:
            continue
        with open(path, "r", encoding="utf-8") as f:
            summaries.append(json.load(f))
    return summaries


def _fmt_pm(mean, sd):
    return f"{mean*100:.2f} ± {sd*100:.2f}"


def build_table(summaries):
    rows = {}
    for s in summaries:
        corpus = s["corpus"]
        sel = s["selection"]
        K = sel["hybrid"]["K"]
        r_eq = sel["equal_rank_used"]
        g_sel = sel["hybrid"]["g"]

        entries = [
            ("centering", "Centering only", "-", "-", "-",
             s["test_metrics"].get("centering")),
            ("global_r%s" % r_eq, "Global-r (matched rank)", "-", r_eq, "-",
             s["test_metrics"].get("global_r%s" % r_eq)),
            ("regional_K%s_r%s" % (K, r_eq), "Regional-r (same K, matched r)",
             K, r_eq, "0", s["test_metrics"].get(
                 "regional_K%s_r%s" % (K, r_eq))),
            ("hybrid_K%s_r%s_g%s" % (K, r_eq, g_sel),
             "Hybrid-g (dev-selected, K=%d)" % K, K, r_eq, g_sel,
             s["test_metrics"].get(
                 "hybrid_K%s_r%s_g%s" % (K, r_eq, g_sel))),
        ]
        if sel["ranks_differ"]:
            r_g = sel["global"]["r"]
            entries.append(("global_r%s" % r_g, "Global-r (dev-selected)",
                            "-", r_g, "-",
                            s["test_metrics"].get("global_r%s" % r_g)))
        for key, label, K_val, r_val, g_val, metrics in entries:
            if metrics is None:
                continue
            row_key = (corpus, label)
            rec = rows.setdefault(row_key, {
                "corpus": corpus, "estimator": label, "K": K_val,
                "r": r_val, "g": g_val,
                "values": {m: [] for m in TABLE_METRICS},
                "measured_rank": [], "seeds": [],
            })
            for m in TABLE_METRICS:
                if m in metrics:
                    rec["values"][m].append(float(metrics[m]))
            rec["seeds"].append(s["seed"])
            diag = s["diagnostics"].get("test_%s" % key)
            if diag is not None:
                rec["measured_rank"].append(int(diag.get("measured_rank", -1)))
    return rows


def render_table(rows):
    header = ("| corpus | estimator | K | g | requested r | measured r | "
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
            corpus, rec["estimator"], rec["K"], rec["g"], rec["r"],
            measured, " | ".join(cells), len(rec["seeds"])))
    return "\n".join(lines)


def build_g_curve(summaries):
    """Hybrid R@10 / MAP as a function of the global share g at the
    selected (K, r), with seed-level points."""
    curve = {}
    for s in summaries:
        corpus = s["corpus"]
        r_eq = s["selection"]["equal_rank_used"]
        for g_str, metrics in s["g_curve"].items():
            rec = curve.setdefault(corpus, {}).setdefault(
                int(g_str), {"seeds": [], "R@10": [], "MAP": [],
                             "g_over_r": int(g_str) / r_eq})
            rec["seeds"].append(s["seed"])
            rec["R@10"].append(float(metrics["R@10"]))
            rec["MAP"].append(float(metrics["MAP"]))
    out = {}
    for corpus, per_g in curve.items():
        out[corpus] = {
            str(g): {
                "seeds": rec["seeds"], "g_over_r": rec["g_over_r"],
                **{m: {"seed_points": rec[m],
                       "mean": float(np.mean(rec[m])),
                       "sd": sample_sd(rec[m])}
                   for m in ("R@10", "MAP")},
            }
            for g, rec in sorted(per_g.items())
        }
    return out


def build_significance(summaries):
    per_corpus = {}
    for s in summaries:
        corpus = s["corpus"]
        for comp, stats in s["paired_stats"].items():
            for m, boot in stats.items():
                per_corpus.setdefault(comp, {}).setdefault(
                    corpus, {}).setdefault(m, []).append({
                        "seed": s["seed"],
                        "mean_delta": boot["mean_delta"],
                        "ci_low": boot["ci_low"],
                        "ci_high": boot["ci_high"],
                        "p_two_sided": boot["p_two_sided"],
                        "n_queries": boot["n_queries"],
                    })
    results = {}
    pvals = {}
    for comp, corpora in sorted(per_corpus.items()):
        results[comp] = {}
        for corpus, metrics in sorted(corpora.items()):
            results[comp][corpus] = {}
            for m, boots in metrics.items():
                deltas = [b["mean_delta"] for b in boots]
                results[comp][corpus][m] = {
                    "per_seed": boots,
                    "mean_delta_across_seeds": float(np.mean(deltas)),
                    "sd_across_seeds": sample_sd(deltas),
                    "all_seed_ci_exclude_zero": bool(all(
                        b["ci_low"] > 0 or b["ci_high"] < 0 for b in boots)),
                }
                if m == "R@10":
                    for b in boots:
                        pvals[f"{comp}|{corpus}|seed{b['seed']}"] = \
                            b["p_two_sided"]
    adjusted = holm_correct(pvals) if pvals else {}
    return results, adjusted


def build_claim_gates(summaries, significance, adjusted_p):
    gates = {}
    for comp, label in (("hybrid_minus_global", "hybrid_vs_global"),
                        ("hybrid_minus_regional", "hybrid_vs_regional")):
        gates[label] = {}
        for corpus, metrics in sorted(significance.get(comp, {}).items()):
            entry = metrics.get("R@10")
            if entry is None:
                continue
            adj_ps = [adjusted_p.get(f"{comp}|{corpus}|seed{b['seed']}")
                      for b in entry["per_seed"]]
            significant = bool(
                entry["all_seed_ci_exclude_zero"]
                and all(p is not None and p < 0.05 for p in adj_ps))
            gates[label][corpus] = {
                "mean_delta_across_seeds": entry["mean_delta_across_seeds"],
                "sd_across_seeds": entry["sd_across_seeds"],
                "holm_adjusted_p": dict(zip(
                    [b["seed"] for b in entry["per_seed"]], adj_ps)),
                "ci_excludes_zero_after_correction": significant,
            }

    # regional marginal value: dev-selected hybrid beats BOTH endpoints
    # (pure global g=r and pure regional g=0 at the same r) on test R@10?
    marginal = {}
    for corpus in sorted({s["corpus"] for s in summaries}):
        per_seed = []
        for s in summaries:
            if s["corpus"] != corpus:
                continue
            sel = s["selection"]
            K, r_eq, g_sel = (sel["hybrid"]["K"],
                              sel["equal_rank_used"], sel["hybrid"]["g"])
            tm = s["test_metrics"]
            hyb = tm.get(f"hybrid_K{K}_r{r_eq}_g{g_sel}", {}).get("R@10")
            glo = tm.get(f"global_r{r_eq}", {}).get("R@10")
            reg = tm.get(f"regional_K{K}_r{r_eq}", {}).get("R@10")
            per_seed.append({
                "seed": s["seed"], "K": K, "r": r_eq, "g": g_sel,
                "interior_g": bool(0 < g_sel < r_eq),
                "hybrid_R@10": hyb, "global_R@10": glo,
                "regional_R@10": reg,
                "beats_both_endpoints": bool(
                    hyb is not None and glo is not None and reg is not None
                    and hyb > glo and hyb > reg),
            })
        n_interior = sum(1 for p in per_seed if p["interior_g"])
        n_beat = sum(1 for p in per_seed if p["beats_both_endpoints"])
        marginal[corpus] = {
            "per_seed": per_seed,
            "n_seeds_interior_g": n_interior,
            "n_seeds_beats_both_endpoints": n_beat,
            "verdict": (
                "regional detail has positive marginal value at protected "
                "global directions" if n_beat == len(per_seed)
                and n_interior == len(per_seed) else
                "no consistent evidence that regional detail adds value "
                "beyond the global directions"),
        }
    gates["regional_marginal_value"] = marginal
    return gates


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--in-dir", default="results/e1b")
    parser.add_argument("--out-dir", default="results/e1b")
    args = parser.parse_args()

    summaries = load_seed_summaries(args.in_dir)
    if not summaries:
        raise SystemExit(f"no e1b_*_seed*.json found in {args.in_dir}")
    print(f"loaded {len(summaries)} seed summaries: "
          f"{sorted((s['corpus'], s['seed']) for s in summaries)}")

    table_rows = build_table(summaries)
    table_md = render_table(table_rows)
    g_curve = build_g_curve(summaries)
    significance, adjusted_p = build_significance(summaries)
    gates = build_claim_gates(summaries, significance, adjusted_p)

    report = {
        "n_summaries": len(summaries),
        "seeds": sorted({s["seed"] for s in summaries}),
        "table": table_md,
        "g_curve": g_curve,
        "significance": significance,
        "holm_adjusted_p": adjusted_p,
        "claim_gates": gates,
    }
    os.makedirs(args.out_dir, exist_ok=True)
    with open(os.path.join(args.out_dir, "e1b_report.json"), "w",
              encoding="utf-8") as f:
        json.dump(report, f, indent=2, ensure_ascii=False)

    with open(os.path.join(args.out_dir, "e1b_hybrid_table.md"), "w",
              encoding="utf-8") as f:
        f.write("# E1b: Hybrid budget ablation — global-first + deflated "
                "regional (same final rank r)\n\n")
        f.write(table_md + "\n\n## Claim gates\n\n")
        for gate in ("hybrid_vs_global", "hybrid_vs_regional"):
            for corpus, g in gates[gate].items():
                f.write(f"- **{gate} / {corpus}** (R@10): "
                        f"Δ={g['mean_delta_across_seeds']*100:+.2f}% ± "
                        f"{g['sd_across_seeds']*100:.2f}; gate="
                        f"{'PASS' if g['ci_excludes_zero_after_correction'] else 'FAIL'}\n")
        for corpus, g in gates["regional_marginal_value"].items():
            f.write(f"- **regional_marginal_value / {corpus}**: "
                    f"interior g on {g['n_seeds_interior_g']}/"
                    f"{len(g['per_seed'])} seeds; beats both endpoints on "
                    f"{g['n_seeds_beats_both_endpoints']}/{len(g['per_seed'])} "
                    f"seeds → {g['verdict']}\n")
    print(f"report → {args.out_dir}/e1b_report.json")
    print(f"table → {args.out_dir}/e1b_hybrid_table.md")
    print("\n" + table_md)


if __name__ == "__main__":
    main()
