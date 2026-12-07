#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""E1b: Hybrid budget ablation — does regional detail have marginal value
once the global principal directions are protected?

Motivated by the E1 finding that Regional-r loses global principal
directions at low rank (membership-count criterion + R_local prefilter),
this experiment tests a hybrid estimator that splits the SAME final rank
budget r into two protected parts:

    V = [ Global top-g  |  deflated-Regional top (r - g) ]

  * Global part: top-g eigenvectors of the shared uncentered residual
    second moment over ALL calibration-fit residuals.
  * Deflation: R' = R - (R V_g) V_g^T, so the regional part is estimated
    on residuals orthogonal to the global block (no double counting; the
    local bases are exactly orthogonal to V_g by construction).
  * Regional part: identical to E1 Regional-r (per-cluster overcomplete
    bases with R_local cap, union SVD) but computed on R' and retaining
    exactly the first (r - g) left singular vectors.

Endpoints g=0 (pure regional) and g=r (pure global) reproduce the E1
estimators, so the g-curve at fixed r is a causal decomposition of the
budget. The predeclared primary comparison is dev-selected Hybrid vs
Global at the same final rank r on the test set; the secondary comparison
is Hybrid vs Regional at the same (K, r).

Protocol: identical to E1 — stratified fit 5% / dev 5% / test 90%,
seeds 42,0,1,2,7, dev selection by R@10 with MRR@10 tie-breaker,
one-shot test evaluation after configuration lock, per-query paired
bootstrap (10,000 resamples), Holm correction.

Usage:
  python -m experiments.e1b_hybrid_budget --corpus sra      --out-dir results/e1b
  python -m experiments.e1b_hybrid_budget --corpus skillret --out-dir results/e1b
"""

import argparse
import json
import os
import time
import numpy as np

from calibration_pipeline import (
    ALL_METRICS,
    _sha256_json,
    apply_centering,
    build_gold_sets,
    evaluate_retrieval,
    fit_query_clusters,
    load_embeddings,
    paired_bootstrap_ci,
    record_stage,
)
from .e1_matched_rank import (
    CANDIDATE_K,
    CANDIDATE_RANKS,
    CORPORA,
    DEV_RATIO,
    FIT_RATIO,
    N_BOOT,
    BOOT_SEED,
    R_LOCAL_CAP,
    SPLIT_SEEDS,
    STRATIFY,
    _numerical_rank_directions,
    _json_default,
    compute_pseudo_residuals,
    estimate_global_directions,
    estimate_regional_directions,
    centering_only_directions,
    evaluate_split,
    holm_correct,
    make_fit_dev_test_split,
    project_and_retrieve,
    sample_sd,
    select_by_dev,
)

# mixing fractions for the global share of the budget, locked before any
# development evaluation; endpoints g=0 and g=r are the E1 estimators
G_FRACS = [0.25, 0.5, 0.75]


def g_grid_for_rank(r):
    """Valid interior global-budget splits for final rank r."""
    if r < 2:
        return []
    gs = set()
    for f in G_FRACS:
        g = int(round(f * r))
        g = max(1, min(r - 1, g))
        gs.add(g)
    return sorted(gs)


# ============================================================
# Hybrid estimator
# ============================================================
def estimate_hybrid_directions(residuals, labels_fit, n_clusters, r, g,
                               r_local_cap=R_LOCAL_CAP):
    """Hybrid(g, r): Global top-g | deflated-Regional top (r-g).

    The two blocks are exactly orthogonal by construction (the regional
    second moment vanishes on span(V_g) after deflation), so the final
    rank is g_eff + (r - g)_eff, capped by numerical ranks.
    """
    n = len(residuals)
    if g < 0 or g > r:
        raise ValueError("g must lie in [0, r]")

    # global block
    cov = residuals.T @ residuals / n
    Vg, n_num_g, eigvals = _numerical_rank_directions(cov, g)
    g_eff = int(Vg.shape[1])

    # deflation
    residuals_d = residuals - (residuals @ Vg) @ Vg.T
    energy_before = float(np.sum(residuals ** 2))
    energy_removed_global = float(np.sum(residuals ** 2)
                                  - np.sum(residuals_d ** 2))

    # regional block on deflated residuals
    r_reg = r - g_eff
    if r_reg > 0:
        Vr, diag_r = estimate_regional_directions(
            residuals_d, labels_fit, n_clusters, r_reg, r_local_cap)
    else:
        Vr = np.empty((residuals.shape[1], 0))
        diag_r = {"measured_rank": 0, "requested_rank": 0,
                  "numerical_rank": 0, "n_valid_clusters": 0,
                  "collected_columns": 0}

    V = np.hstack([Vg, Vr])
    # exact-orthogonality sanity check (deviation only from floating point)
    gram = V.T @ V
    ortho_err = float(np.abs(gram - np.eye(V.shape[1])).max())

    diag = {
        "estimator": "hybrid",
        "n_clusters": int(n_clusters),
        "r_local_cap": int(r_local_cap),
        "requested_rank": int(r),
        "requested_global_rank": int(g),
        "measured_global_rank": g_eff,
        "measured_regional_rank": int(Vr.shape[1]),
        "measured_rank": int(V.shape[1]),
        "global_numerical_rank": int(n_num_g),
        "regional_numerical_rank": diag_r.get("numerical_rank"),
        "residual_energy_before": energy_before,
        "residual_energy_removed_by_global": energy_removed_global,
        "global_energy_share": (energy_removed_global / energy_before
                                if energy_before > 0 else 0.0),
        "global_top_eigenvalues": [float(x) for x in eigvals[:max(g, 8)]],
        "union_singular_values": diag_r.get("union_singular_values"),
        "regional_details": diag_r.get("cluster_details"),
        "orthogonality_error": ortho_err,
    }
    return V, diag


# ============================================================
# Per-seed experiment
# ============================================================
def run_seed(corpus, emb_dir, seed, top_k, retrieval_backend, block_size,
             out_dir, r_candidates=CANDIDATE_RANKS, k_candidates=CANDIDATE_K):
    tag = f"{corpus}_seed{seed}"
    print(f"\n{'='*78}\nE1b {tag}: hybrid budget ablation\n{'='*78}")

    runtime = {}
    with record_stage(runtime, "load"):
        skill_emb, query_emb, skill_ids, query_meta = load_embeddings(emb_dir)
        from calibration_pipeline import _query_ids
        query_ids = _query_ids(query_meta)
        gold_index_sets, ds_labels, gold_stats = build_gold_sets(
            query_meta, skill_ids, return_stats=True)

    with record_stage(runtime, "split"):
        fit_idx, dev_idx, test_idx = make_fit_dev_test_split(ds_labels, seed)
        print(f"  split: fit={len(fit_idx)}, dev={len(dev_idx)}, "
              f"test={len(test_idx)}")

    with record_stage(runtime, "centering"):
        skill_work, query_work, mu_s = apply_centering(
            skill_emb, query_emb, return_mean=True)

    with record_stage(runtime, "residuals"):
        residuals, pseudo_top1 = compute_pseudo_residuals(
            query_work, skill_work, fit_idx, retrieval_backend, block_size)
        print(f"  residuals: {residuals.shape}")

    # cluster labels per K (identical rule/seeds as E1 → comparable)
    cluster_labels_cache = {}
    for K in k_candidates:
        with record_stage(runtime, f"cluster_K{K}"):
            labels, _ = fit_query_clusters(query_work, fit_idx, K, seed)
        cluster_labels_cache[K] = labels[fit_idx]

    def _dev_eval(V):
        rankings = project_and_retrieve(
            skill_work, query_work, dev_idx, V, top_k,
            retrieval_backend, block_size)
        results, _ = evaluate_split(rankings, gold_index_sets, ds_labels,
                                    query_ids, dev_idx, top_k)
        return {m: results["OVERALL"][m] for m in ALL_METRICS}

    # ---- development sweeps ----
    global_dev, regional_dev, hybrid_dev = {}, {}, {}
    per_config_diag = {}

    for r in r_candidates:
        with record_stage(runtime, f"dev_global_r{r}"):
            V, diag = estimate_global_directions(residuals, r)
            global_dev[r] = _dev_eval(V)
            diag.update({"split": "dev"})
            per_config_diag[f"global_r{r}"] = diag

    for K in k_candidates:
        for r in r_candidates:
            with record_stage(runtime, f"dev_regional_K{K}_r{r}"):
                V, diag = estimate_regional_directions(
                    residuals, cluster_labels_cache[K], K, r)
                regional_dev[(K, r)] = _dev_eval(V)
                diag.update({"split": "dev"})
                per_config_diag[f"regional_K{K}_r{r}"] = diag

    n_hybrid_cells = 0
    for K in k_candidates:
        for r in r_candidates:
            for g in g_grid_for_rank(r):
                with record_stage(runtime, f"dev_hybrid_K{K}_r{r}_g{g}"):
                    V, diag = estimate_hybrid_directions(
                        residuals, cluster_labels_cache[K], K, r, g)
                    hybrid_dev[(K, r, g)] = _dev_eval(V)
                    diag.update({"split": "dev"})
                    per_config_diag[f"hybrid_K{K}_r{r}_g{g}"] = diag
                    n_hybrid_cells += 1
    print(f"  dev cells: global={len(global_dev)}, "
          f"regional={len(regional_dev)}, hybrid={n_hybrid_cells}")

    # ---- development selection ----
    hybrid_scores = {f"K{k}_r{r}_g{g}": v
                     for (k, r, g), v in hybrid_dev.items()}
    best_hybrid_key = select_by_dev(hybrid_scores)
    _, best_r_h, best_g_h = (int(x[1:]) for x in best_hybrid_key.split("_"))
    best_K_h = int(best_hybrid_key.split("_")[0][1:])

    global_scores = {f"r{r}": v for r, v in global_dev.items()}
    best_r_global = int(select_by_dev(global_scores)[1:])
    print(f"  dev selection: Hybrid (K={best_K_h}, r={best_r_h}, "
          f"g={best_g_h}), Global r={best_r_global}")

    # ---- one-shot test evaluation after configuration lock ----
    test_records = {}
    per_query_test = {}
    test_rankings_store = {}

    def _eval_test(name, V, diag_extra=None):
        timings = {}
        rankings = project_and_retrieve(
            skill_work, query_work, test_idx, V, top_k,
            retrieval_backend, block_size, timings)
        results, details = evaluate_split(rankings, gold_index_sets,
                                          ds_labels, query_ids, test_idx,
                                          top_k)
        test_records[name] = {m: results["OVERALL"][m] for m in ALL_METRICS}
        per_query_test[name] = {
            "query_ids": [rec["query_id"] for rec in details["per_query"]],
            "metrics": details["metric_arrays"],
        }
        test_rankings_store[name] = details["rankings"]
        if diag_extra:
            per_config_diag[f"test_{name}"] = dict(diag_extra,
                                                   timings=timings,
                                                   split="test")
        return results

    with record_stage(runtime, "test_centering"):
        V0, d0 = centering_only_directions(skill_work.shape[1])
        _eval_test("centering", V0, d0)

    # primary: hybrid (selected) vs global at the SAME final rank
    equal_rank = best_r_h
    with record_stage(runtime, "test_hybrid_selected"):
        Vh, dh = estimate_hybrid_directions(
            residuals, cluster_labels_cache[best_K_h], best_K_h,
            best_r_h, best_g_h)
        _eval_test(f"hybrid_K{best_K_h}_r{best_r_h}_g{best_g_h}", Vh, dh)
    with record_stage(runtime, "test_global_matched"):
        Vg, dg = estimate_global_directions(residuals, equal_rank)
        _eval_test(f"global_r{equal_rank}", Vg, dg)
    with record_stage(runtime, "test_global_selected"):
        if best_r_global != equal_rank:
            Vg2, dg2 = estimate_global_directions(residuals, best_r_global)
            _eval_test(f"global_r{best_r_global}", Vg2, dg2)
    # secondary: hybrid vs regional at the same (K, r)
    with record_stage(runtime, "test_regional_matched"):
        Vr, dr = estimate_regional_directions(
            residuals, cluster_labels_cache[best_K_h], best_K_h, equal_rank)
        _eval_test(f"regional_K{best_K_h}_r{equal_rank}", Vr, dr)

    # ---- g-curve at the selected (K, r): causal budget decomposition ----
    # endpoints g=0 (pure regional) and g=r (pure global) reuse the test
    # rows above; interior points are evaluated once here (diagnostic
    # causal analysis, not part of the selection).
    g_curve = {"0": test_records[f"regional_K{best_K_h}_r{equal_rank}"],
               str(equal_rank): test_records[f"global_r{equal_rank}"]}
    for g in g_grid_for_rank(equal_rank):
        if g == best_g_h:
            g_curve[str(g)] = test_records[
                f"hybrid_K{best_K_h}_r{best_r_h}_g{best_g_h}"]
            continue
        with record_stage(runtime, f"test_gcurve_g{g}"):
            Vc, dc = estimate_hybrid_directions(
                residuals, cluster_labels_cache[best_K_h], best_K_h,
                equal_rank, g)
            _eval_test(f"hybrid_gcurve_g{g}", Vc, dc)
            g_curve[str(g)] = test_records[f"hybrid_gcurve_g{g}"]

    # ---- per-query paired statistics ----
    key_hyb = f"hybrid_K{best_K_h}_r{best_r_h}_g{best_g_h}"
    key_glob = f"global_r{equal_rank}"
    key_reg = f"regional_K{best_K_h}_r{equal_rank}"
    paired_stats = {}
    for comp_name, key_a, key_b in (
            ("hybrid_minus_global", key_hyb, key_glob),
            ("hybrid_minus_regional", key_hyb, key_reg)):
        pa, pb = per_query_test[key_a], per_query_test[key_b]
        paired_stats[comp_name] = {}
        for metric in ("R@10", "R@1", "MAP", "MRR@10", "nDCG@10"):
            a = np.asarray(pa["metrics"][metric], dtype=np.float64)
            b = np.asarray(pb["metrics"][metric], dtype=np.float64)
            paired_stats[comp_name][metric] = paired_bootstrap_ci(
                a, b, n_boot=N_BOOT, seed=BOOT_SEED)

    seed_summary = {
        "corpus": corpus,
        "seed": int(seed),
        "experiment": "e1b_hybrid_budget",
        "config": {
            "fit_ratio": FIT_RATIO, "dev_ratio": DEV_RATIO,
            "stratify": STRATIFY, "r_candidates": r_candidates,
            "k_candidates": k_candidates, "r_local_cap": R_LOCAL_CAP,
            "g_fracs": G_FRACS,
            "n_dev_evals": {
                "global": len(global_dev),
                "regional": len(regional_dev),
                "hybrid": n_hybrid_cells,
            },
            "top_k": top_k, "retrieval_backend": retrieval_backend,
            "block_size": block_size, "n_boot": N_BOOT,
            "boot_seed": BOOT_SEED,
            "n_skills": int(skill_emb.shape[0]),
            "n_queries": int(query_emb.shape[0]),
            "n_fit": int(len(fit_idx)), "n_dev": int(len(dev_idx)),
            "n_test": int(len(test_idx)),
        },
        "split": {
            "fit_indices": fit_idx.tolist(),
            "dev_indices": dev_idx.tolist(),
            "test_indices": test_idx.tolist(),
            "fit_query_ids": [query_ids[i] for i in fit_idx],
            "dev_query_ids": [query_ids[i] for i in dev_idx],
            "test_query_ids": [query_ids[i] for i in test_idx],
            "all_query_ids_hash": _sha256_json(query_ids),
        },
        "selection": {
            "hybrid": {"K": best_K_h, "r": best_r_h, "g": best_g_h,
                       "key": best_hybrid_key},
            "global": {"r": best_r_global},
            "equal_rank_used": int(equal_rank),
            "ranks_differ": bool(best_r_h != best_r_global),
        },
        "dev_metrics": {
            "global": {str(r): v for r, v in global_dev.items()},
            "regional": {f"K{k}_r{r}": v
                         for (k, r), v in regional_dev.items()},
            "hybrid": {f"K{k}_r{r}_g{g}": v
                       for (k, r, g), v in hybrid_dev.items()},
        },
        "test_metrics": test_records,
        "per_query_test": {
            name: {
                "query_ids": pq["query_ids"],
                "metrics": pq["metrics"],
                "top_rankings": (np.asarray(test_rankings_store[name])[:, :100]
                                 .tolist()),
            }
            for name, pq in per_query_test.items()
        },
        "g_curve": g_curve,
        "paired_stats": paired_stats,
        "diagnostics": per_config_diag,
        "gold_stats": gold_stats,
        "runtime": runtime,
    }

    os.makedirs(out_dir, exist_ok=True)
    out_path = os.path.join(out_dir, f"e1b_{tag}.json")
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(seed_summary, f, indent=2, ensure_ascii=False,
                  default=_json_default)
    print(f"  seed summary saved to {out_path}")
    return seed_summary


# ============================================================
# CLI
# ============================================================
def parse_args():
    parser = argparse.ArgumentParser(
        description="E1b: hybrid budget ablation (global-first + "
                    "deflated regional)")
    parser.add_argument("--corpus", choices=sorted(CORPORA) + ["both"],
                        default="both")
    parser.add_argument("--emb-root", default=".")
    parser.add_argument("--out-dir", default="results/e1b")
    parser.add_argument("--seeds", type=int, nargs="+", default=SPLIT_SEEDS)
    parser.add_argument("--top-k", type=int, default=1000)
    parser.add_argument("--retrieval-backend", default="numpy")
    parser.add_argument("--block-size", type=int, default=256)
    return parser.parse_args()


def main():
    args = parse_args()
    corpora = (sorted(CORPORA) if args.corpus == "both" else [args.corpus])
    for corpus in corpora:
        emb_dir = os.path.join(args.emb_root, f"embeddings_{corpus}")
        if not os.path.isdir(emb_dir):
            emb_dir = CORPORA[corpus]
        for seed in args.seeds:
            run_seed(corpus, emb_dir, seed, args.top_k,
                     args.retrieval_backend, args.block_size, args.out_dir)
    print("\nE1b per-seed runs complete. Aggregate with "
          "e1b_hybrid_report.py once all seeds are finished.")


if __name__ == "__main__":
    main()
