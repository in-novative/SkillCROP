#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""E1: Fixed-final-rank global versus regional residual projection.

Implements the protocol in ipm-additional-experiments-2026-10-14.md (E1):

  Estimators (all share skill mean, centered embeddings, pseudo-top1 residual
  definition, cosine retrieval; the ONLY difference is how the residual
  subspace is estimated):
    1. centering  — remove zero residual directions (no projection)
    2. global     — one uncentered second moment over ALL calibration-fit
                    residuals, retain its top-r eigenvectors
    3. regional   — per-cluster overcomplete local bases (R_local cap),
                    concatenate, SVD, retain exactly the FIRST r left
                    singular vectors
    4. regional-weighted — regional with sqrt(cluster-size) weights applied
                    to the local bases before the union SVD

  Split (per seed): calibration-fit 5% / development 5% / test 90%.
  (K, r) for Regional and r for Global are chosen on development R@10 with
  MRR@10 tie-breaker; the test set is evaluated once after selection.

Usage:
  python -m experiments.e1_matched_rank --corpus sra      --out-dir results/e1
  python -m experiments.e1_matched_rank --corpus skillret --out-dir results/e1
"""

import argparse
import hashlib
import json
import os
import time
import numpy as np

from calibration_pipeline import (
    ALL_METRICS,
    _sha256_json,
    _validate_index_array,
    apply_centering,
    build_gold_sets,
    evaluate_retrieval,
    fit_query_clusters,
    l2_normalize_rows,
    load_embeddings,
    paired_bootstrap_ci,
    retrieve_topk_backend,
    apply_low_rank_projection,
    record_stage,
)

# ============================================================
# Protocol constants (locked before development selection)
# ============================================================
SPLIT_SEEDS = [42, 0, 1, 2, 7]
FIT_RATIO = 0.05          # calibration-fit fraction
DEV_RATIO = 0.05          # development fraction (carved from the 95%)
CANDIDATE_RANKS = [1, 2, 4, 8, 12, 16, 24]
CANDIDATE_K = [2, 4, 6, 8, 13]
R_LOCAL_CAP = 8           # local overcomplete rank cap, fixed in advance
N_BOOT = 10000
BOOT_SEED = 42
STRATIFY = True           # stratify the split by dataset label

EMB_ROOT = "."
CORPORA = {
    "sra": os.path.join(EMB_ROOT, "embeddings_sra"),
    "skillret": os.path.join(EMB_ROOT, "embeddings_skillret"),
}

# Numerical-rank tolerance shared by every estimator so the final-rank cap
# is identical across methods (protocol: "capped by the numerical rank
# available to every compared estimator").
SVD_REL_TOL = np.finfo(np.float32).eps
SVD_ABS_TOL = 1e-7


# ============================================================
# Split construction
# ============================================================
def make_fit_dev_test_split(ds_labels, seed, fit_ratio=FIT_RATIO,
                            dev_ratio=DEV_RATIO, stratify=STRATIFY):
    """Disjoint calibration-fit / development / test split.

    Stratified by dataset label when ``stratify`` is True so every dataset
    is represented in the small fit/dev partitions.
    """
    n = len(ds_labels)
    rng = np.random.default_rng(seed)
    ds = np.asarray(ds_labels)
    fit_parts, rest_parts = [], []
    if stratify:
        for label in sorted(set(ds.tolist())):
            idx = np.where(ds == label)[0]
            perm = rng.permutation(idx)
            n_fit = max(1, int(round(len(idx) * fit_ratio)))
            fit_parts.append(perm[:n_fit])
            rest_parts.append(perm[n_fit:])
    else:
        perm = rng.permutation(n)
        n_fit = max(1, int(n * fit_ratio))
        fit_parts.append(perm[:n_fit])
        rest_parts.append(perm[n_fit:])
    fit = np.sort(np.concatenate(fit_parts))
    rest = np.concatenate(rest_parts)

    # carve dev out of the remaining queries, stratified likewise
    dev_parts, test_parts = [], []
    if stratify:
        rng_rest = np.random.default_rng(seed + 1000)
        rest_ds = ds[rest]
        # shuffle the rest while keeping dataset alignment
        shuffle = rng_rest.permutation(len(rest))
        rest = rest[shuffle]
        rest_ds = ds[rest]
        for label in sorted(set(rest_ds.tolist())):
            idx = np.where(rest_ds == label)[0]
            n_dev = max(1, int(round(len(idx) * dev_ratio / (1.0 - fit_ratio))))
            dev_parts.append(rest[idx[:n_dev]])
            test_parts.append(rest[idx[n_dev:]])
    else:
        n_dev = max(1, int(n * dev_ratio))
        dev_parts.append(rest[:n_dev])
        test_parts.append(rest[n_dev:])
    dev = np.sort(np.concatenate(dev_parts))
    test = np.sort(np.concatenate(test_parts))

    fit = _validate_index_array(fit, n, "fit")
    dev = _validate_index_array(dev, n, "dev")
    test = _validate_index_array(test, n, "test")
    for name_a, a in (("fit", fit), ("dev", dev), ("test", test)):
        for name_b, b in (("fit", fit), ("dev", dev), ("test", test)):
            if name_a < name_b and np.intersect1d(a, b).size:
                raise ValueError(f"{name_a} and {name_b} overlap")
    if len(fit) == 0 or len(dev) == 0 or len(test) == 0:
        raise ValueError("fit/dev/test must all be non-empty")
    return fit, dev, test


# ============================================================
# Residual computation (shared, identical for all estimators)
# ============================================================
def compute_pseudo_residuals(query_centered, skill_centered, fit_indices,
                             retrieval_backend="numpy", block_size=256):
    """Pseudo top-1 matching residuals q - skill(pseudo top-1), unnormalized.

    This is the shared residual definition: the ONLY intended difference
    between estimators is how the candidate residual subspace is estimated.
    """
    q = np.asarray(query_centered, dtype=np.float64)[fit_indices]
    skill_f64 = np.asarray(skill_centered, dtype=np.float64)
    rankings = retrieve_topk_backend(q, skill_f64, 1, retrieval_backend, block_size)
    residuals = q - skill_f64[rankings[:, 0]]
    return residuals, rankings[:, 0]


def _numerical_rank_directions(second_moment, r, abs_tol=SVD_ABS_TOL):
    """Top-r eigenvectors of an uncentered second moment, capped by a shared
    numerical-rank tolerance. Returns (V, n_numeric, eigenvalues)."""
    eigenvalues, eigenvectors = np.linalg.eigh(second_moment)
    order = np.argsort(eigenvalues)[::-1]
    eigenvalues = eigenvalues[order]
    eigenvectors = eigenvectors[:, order]
    tol = max(abs_tol, SVD_REL_TOL * eigenvalues[0] if len(eigenvalues) else 0.0)
    n_numeric = int((eigenvalues > tol).sum())
    keep = min(int(r), n_numeric)
    return eigenvectors[:, :keep], n_numeric, eigenvalues


def estimate_global_directions(residuals, r):
    """Estimator 2: one uncentered residual second moment over ALL fit
    residuals; retain its top-r eigenvectors."""
    n = len(residuals)
    cov = residuals.T @ residuals / n
    V, n_numeric, eigvals = _numerical_rank_directions(cov, r)
    diag = {
        "estimator": "global",
        "n_fit_residuals": int(n),
        "requested_rank": int(r),
        "measured_rank": int(V.shape[1]),
        "numerical_rank": int(n_numeric),
        "top_eigenvalues": [float(x) for x in eigvals[:max(r, 8)]],
        "total_energy": float(np.trace(cov)),
    }
    return V, diag


def _cluster_local_basis(residuals_cluster, r_local):
    """Local overcomplete basis for one cluster: uncentered second moment,
    retain up to ``r_local`` top eigenvectors (or fewer if numerically rank
    deficient)."""
    n = len(residuals_cluster)
    if n == 0:
        return None, None
    cov = residuals_cluster.T @ residuals_cluster / n
    V, n_numeric, eigvals = _numerical_rank_directions(cov, r_local)
    if V.shape[1] == 0:
        return None, None
    energy = float(np.trace(cov))
    captured = float(eigvals[:V.shape[1]].sum())
    info = {
        "n_train": int(n),
        "local_rank": int(V.shape[1]),
        "numerical_rank": int(n_numeric),
        "top_eigenvalues": [float(x) for x in eigvals[:r_local]],
        "captured_energy_ratio": (captured / energy) if energy > 0 else 0.0,
    }
    return V, info


def estimate_regional_directions(residuals, labels_fit, n_clusters, r,
                                 r_local_cap=R_LOCAL_CAP, weighted=False):
    """Estimator 3/4: per-cluster overcomplete bases, concatenated, then a
    single SVD retaining exactly the first r left singular vectors.

    ``weighted=True`` applies sqrt(cluster-size) weights to each local basis
    before the union SVD (secondary estimator 4).
    """
    V_parts, cluster_infos = [], []
    for c in range(n_clusters):
        mask = labels_fit == c
        n_c = int(mask.sum())
        r_local = min(r_local_cap, max(n_c - 1, 0))
        if n_c < 2 or r_local < 1:
            cluster_infos.append({
                "cluster": int(c), "n_train": n_c,
                "local_rank": 0, "skipped": True,
                "skip_reason": ("empty" if n_c == 0 else
                                "fewer than 2 fit queries"),
            })
            continue
        Vc, info = _cluster_local_basis(residuals[mask], r_local)
        if Vc is None:
            cluster_infos.append({
                "cluster": int(c), "n_train": n_c,
                "local_rank": 0, "skipped": True,
                "skip_reason": "numerically rank deficient",
            })
            continue
        info["cluster"] = int(c)
        info["skipped"] = False
        if weighted:
            Vc = Vc * np.sqrt(n_c)
        V_parts.append(Vc)
        cluster_infos.append(info)

    if not V_parts:
        raise ValueError("no cluster produced a valid local basis")
    V_all = np.hstack(V_parts)
    U, sv, _ = np.linalg.svd(V_all, full_matrices=False)
    tol = max(SVD_ABS_TOL, SVD_REL_TOL * max(V_all.shape) * (sv[0] if len(sv) else 0.0))
    n_numeric = int((sv > tol).sum())
    keep = min(int(r), n_numeric)
    V = U[:, :keep]
    diag = {
        "estimator": "regional-weighted" if weighted else "regional",
        "n_clusters": int(n_clusters),
        "r_local_cap": int(r_local_cap),
        "collected_columns": int(V_all.shape[1]),
        "n_valid_clusters": len(V_parts),
        "skipped_clusters": [c["cluster"] for c in cluster_infos if c.get("skipped")],
        "requested_rank": int(r),
        "measured_rank": int(V.shape[1]),
        "numerical_rank": int(n_numeric),
        "union_singular_values": [float(x) for x in sv[:max(r * 2, 16)]],
        "cluster_details": cluster_infos,
    }
    return V, diag


def centering_only_directions(dim):
    """Estimator 1: remove zero residual directions."""
    return np.empty((dim, 0), dtype=np.float32), {
        "estimator": "centering", "requested_rank": 0, "measured_rank": 0,
    }


# ============================================================
# Evaluation helpers
# ============================================================
def project_and_retrieve(skill_centered, query_centered, eval_indices,
                         directions, top_k, retrieval_backend="numpy",
                         block_size=256, timings=None):
    """Apply I - V V^T once to all skills and the evaluated queries, then
    cosine retrieval. Records index-build / query latency in ``timings``."""
    skill_f64 = np.asarray(skill_centered, dtype=np.float64)
    query_eval = np.asarray(query_centered, dtype=np.float64)[eval_indices]
    t0 = time.perf_counter()
    skill_proj = apply_low_rank_projection(skill_f64, directions, block_size)
    t1 = time.perf_counter()
    query_proj = apply_low_rank_projection(query_eval, directions, block_size)
    t2 = time.perf_counter()
    rankings = retrieve_topk_backend(query_proj, skill_proj, top_k,
                                     retrieval_backend, block_size)
    t3 = time.perf_counter()
    if timings is not None:
        timings["index_build_seconds"] = float(t1 - t0)
        timings["query_project_seconds"] = float(t2 - t1)
        timings["query_retrieval_seconds"] = float(t3 - t2)
    return rankings


def evaluate_split(rankings, gold_index_sets, ds_labels, query_ids,
                   eval_indices, top_k):
    """Evaluate rankings on the given global query indices."""
    gold = [gold_index_sets[i] for i in eval_indices]
    ds = [ds_labels[i] for i in eval_indices]
    qids = [query_ids[i] for i in eval_indices]
    results, details = evaluate_retrieval(
        rankings, gold, ds, query_ids=qids, return_details=True,
        include_macro_dataset=True, group_labels={"dataset": ds})
    # attach gold-skill hit@k for retrieval diagnostics
    details["stats"]["n_eval"] = int(len(eval_indices))
    details["rankings"] = rankings[:, :min(top_k, rankings.shape[1])].tolist()
    return results, details


def select_by_dev(dev_scores, metric="R@10", tiebreak="MRR@10"):
    """Pick the best configuration by development metric with a predeclared
    tie-breaker. ``dev_scores`` maps config-key -> {metric: value}."""
    best_key, best_val, best_tie = None, None, None
    for key in sorted(dev_scores):
        val = dev_scores[key][metric]
        tie = dev_scores[key][tiebreak]
        if (best_val is None or val > best_val
                or (val == best_val and tie > best_tie)):
            best_key, best_val, best_tie = key, val, tie
    return best_key


def holm_correct(pvals):
    """Holm step-down correction. Returns adjusted p-values keyed like input."""
    items = sorted(pvals.items(), key=lambda kv: kv[1])
    m = len(items)
    adjusted, running = {}, 0.0
    for i, (key, p) in enumerate(items):
        adj = min(1.0, (m - i) * p)
        running = max(running, adj)
        adjusted[key] = running
    return adjusted


def sample_sd(values):
    arr = np.asarray(values, dtype=np.float64)
    return float(arr.std(ddof=1)) if len(arr) > 1 else 0.0


# ============================================================
# Per-seed experiment
# ============================================================
def run_seed(corpus, emb_dir, seed, top_k, retrieval_backend, block_size,
             out_dir, r_candidates=CANDIDATE_RANKS, k_candidates=CANDIDATE_K):
    """Run the full E1 protocol for one corpus and one split seed.

    Returns the summary dict for this seed (also written to disk).
    """
    tag = f"{corpus}_seed{seed}"
    print(f"\n{'='*78}\nE1 {tag}: fit/dev/test = "
          f"{FIT_RATIO:.0%}/{DEV_RATIO:.0%}/{1-FIT_RATIO-DEV_RATIO:.0%}\n{'='*78}")

    runtime = {}
    with record_stage(runtime, "load"):
        skill_emb, query_emb, skill_ids, query_meta = load_embeddings(emb_dir)
        from calibration_pipeline import _query_ids
        query_ids = _query_ids(query_meta)
        gold_index_sets, ds_labels, gold_stats = build_gold_sets(
            query_meta, skill_ids, return_stats=True)

    # ---- shared split ----
    with record_stage(runtime, "split"):
        fit_idx, dev_idx, test_idx = make_fit_dev_test_split(ds_labels, seed)
        print(f"  split: fit={len(fit_idx)}, dev={len(dev_idx)}, test={len(test_idx)}")

    # ---- Step 1: shared centering (skill mean over ALL skills, identical
    #      to the main experiment) ----
    with record_stage(runtime, "centering"):
        skill_work, query_work, mu_s = apply_centering(
            skill_emb, query_emb, return_mean=True)

    # ---- shared residuals on calibration-fit queries (identical for every
    #      estimator: same pseudo-anchor rule, same unnormalized residual) ----
    with record_stage(runtime, "residuals"):
        residuals, pseudo_top1 = compute_pseudo_residuals(
            query_work, skill_work, fit_idx, retrieval_backend, block_size)
        print(f"  residuals: {residuals.shape}")

    # ---- development sweep ----
    # Global: r grid (|r| evaluations). Regional: (K, r) grid, but to give
    # Global and Regional the same number of development evaluations, Global
    # is scored once per rank and Regional once per (K, r) pair; both
    # estimators get |K grid| * |r grid| scored cells by scoring Global
    # under every K too (its result is K-invariant, recorded once per K
    # and used for the equality-of-evaluations accounting).
    global_dev = {}       # r -> metrics
    regional_dev = {}     # (K, r) -> metrics
    regional_w_dev = {}   # (K, r) -> metrics (secondary)
    per_config_diag = {}

    # cluster labels are re-fit per K on the fit queries only
    cluster_labels_cache, cluster_centers_cache = {}, {}
    for K in k_candidates:
        with record_stage(runtime, f"cluster_K{K}"):
            labels, km = fit_query_clusters(
                query_work, fit_idx, K, seed)
        cluster_labels_cache[K] = labels
        cluster_centers_cache[K] = (km.cluster_centers_
                                    if hasattr(km, "cluster_centers_")
                                    else None)

    # 1) centering-only dev reference (K-independent)
    with record_stage(runtime, "dev_centering"):
        timings = {}
        rankings = project_and_retrieve(
            skill_work, query_work, dev_idx,
            centering_only_directions(skill_work.shape[1])[0],
            top_k, retrieval_backend, block_size, timings)
        results, _ = evaluate_split(rankings, gold_index_sets, ds_labels,
                                    query_ids, dev_idx, top_k)
        centering_dev = {m: results["OVERALL"][m] for m in ALL_METRICS}

    # 2) Global-r sweep
    for r in r_candidates:
        with record_stage(runtime, f"dev_global_r{r}"):
            V, diag = estimate_global_directions(residuals, r)
            timings = {}
            rankings = project_and_retrieve(
                skill_work, query_work, dev_idx, V, top_k,
                retrieval_backend, block_size, timings)
            results, _ = evaluate_split(rankings, gold_index_sets, ds_labels,
                                        query_ids, dev_idx, top_k)
            global_dev[r] = {m: results["OVERALL"][m] for m in ALL_METRICS}
            diag.update({"timings": timings, "split": "dev"})
            per_config_diag[f"global_r{r}"] = diag

    # 3) Regional sweep (K, r) + secondary weighted variant
    labels_fit_cache = {K: cluster_labels_cache[K][fit_idx] for K in k_candidates}
    for K in k_candidates:
        for r in r_candidates:
            with record_stage(runtime, f"dev_regional_K{K}_r{r}"):
                V, diag = estimate_regional_directions(
                    residuals, labels_fit_cache[K], K, r, weighted=False)
                timings = {}
                rankings = project_and_retrieve(
                    skill_work, query_work, dev_idx, V, top_k,
                    retrieval_backend, block_size, timings)
                results, _ = evaluate_split(rankings, gold_index_sets,
                                            ds_labels, query_ids, dev_idx,
                                            top_k)
                regional_dev[(K, r)] = {m: results["OVERALL"][m]
                                        for m in ALL_METRICS}
                diag.update({"timings": timings, "split": "dev"})
                per_config_diag[f"regional_K{K}_r{r}"] = diag

                # secondary estimator: sqrt cluster-size weighting
                Vw, diagw = estimate_regional_directions(
                    residuals, labels_fit_cache[K], K, r, weighted=True)
                rankings_w = project_and_retrieve(
                    skill_work, query_work, dev_idx, Vw, top_k,
                    retrieval_backend, block_size)
                results_w, _ = evaluate_split(rankings_w, gold_index_sets,
                                              ds_labels, query_ids, dev_idx,
                                              top_k)
                regional_w_dev[(K, r)] = {m: results_w["OVERALL"][m]
                                          for m in ALL_METRICS}
                diagw.update({"split": "dev"})
                per_config_diag[f"regionalw_K{K}_r{r}"] = diagw

    # ---- development selection ----
    # Regional: choose (K, r) by dev R@10, MRR@10 tie-breaker
    regional_scores = {f"K{k}_r{r}": v
                       for (k, r), v in regional_dev.items()}
    best_regional_key = select_by_dev(regional_scores)
    best_K, best_r_regional = (int(x[1:]) for x in best_regional_key.split("_"))
    # Global: choose r by dev R@10, MRR@10 tie-breaker
    global_scores = {f"r{r}": v for r, v in global_dev.items()}
    best_global_key = select_by_dev(global_scores)
    best_r_global = int(best_global_key[1:])
    print(f"  dev selection: Regional (K={best_K}, r={best_r_regional}), "
          f"Global r={best_r_global}")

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

    # centering only
    with record_stage(runtime, "test_centering"):
        V0, d0 = centering_only_directions(skill_work.shape[1])
        _eval_test("centering", V0, d0)

    # equal-rank primary comparison: Global and Regional at the SAME final
    # rank. The protocol fixes the primary test comparison at the selected
    # Regional rank, and also reports the full common-rank curve when dev
    # selects different ranks.
    equal_rank = best_r_regional
    test_ranks = sorted(set(r_candidates) | {equal_rank, best_r_global})

    with record_stage(runtime, "test_global"):
        Vg, dg = estimate_global_directions(residuals, equal_rank)
        _eval_test(f"global_r{equal_rank}", Vg, dg)
    with record_stage(runtime, "test_global_selected"):
        if best_r_global != equal_rank:
            Vg2, dg2 = estimate_global_directions(residuals, best_r_global)
            _eval_test(f"global_r{best_r_global}", Vg2, dg2)
    with record_stage(runtime, "test_regional"):
        Vr, dr = estimate_regional_directions(
            residuals, labels_fit_cache[best_K], best_K, equal_rank)
        _eval_test(f"regional_K{best_K}_r{equal_rank}", Vr, dr)
    with record_stage(runtime, "test_regional_selected"):
        if best_r_regional != equal_rank:
            Vr2, dr2 = estimate_regional_directions(
                residuals, labels_fit_cache[best_K], best_K, best_r_regional)
            _eval_test(f"regional_K{best_K}_r{best_r_regional}", Vr2, dr2)
    with record_stage(runtime, "test_regional_weighted"):
        Vw, dw = estimate_regional_directions(
            residuals, labels_fit_cache[best_K], best_K, equal_rank,
            weighted=True)
        _eval_test(f"regionalw_K{best_K}_r{equal_rank}", Vw, dw)

    def _rank_only_metrics(V):
        rankings = project_and_retrieve(
            skill_work, query_work, test_idx, V, top_k,
            retrieval_backend, block_size)
        results, details = evaluate_split(rankings, gold_index_sets,
                                          ds_labels, query_ids, test_idx,
                                            top_k)
        return ({m: results["OVERALL"][m] for m in ALL_METRICS},
                details)

    # common-rank curve at every candidate rank (causal analysis when dev
    # selects different ranks)
    curve = {}
    for r in test_ranks:
        if r == equal_rank:
            curve[r] = {
                "global": test_records[f"global_r{equal_rank}"],
                "regional": test_records[f"regional_K{best_K}_r{equal_rank}"],
                "regional_weighted": test_records[f"regionalw_K{best_K}_r{equal_rank}"],
            }
            continue
        with record_stage(runtime, f"test_curve_r{r}"):
            Vg_c, dg_c = estimate_global_directions(residuals, r)
            rg_g, _ = _rank_only_metrics(Vg_c)
            Vr_c, dr_c = estimate_regional_directions(
                residuals, labels_fit_cache[best_K], best_K, r)
            rg_r, _ = _rank_only_metrics(Vr_c)
            curve[r] = {"global": rg_g, "regional": rg_r}
            per_config_diag[f"test_global_r{r}"] = dg_c
            per_config_diag[f"test_regional_r{r}"] = dr_c

    # ---- per-query paired statistics (Regional - Global at equal rank) ----
    stats = {}
    key_reg = f"regional_K{best_K}_r{equal_rank}"
    key_glob = f"global_r{equal_rank}"
    pq_reg, pq_glob = per_query_test[key_reg], per_query_test[key_glob]
    for metric in ("R@10", "R@1", "MAP", "MRR@10", "nDCG@10"):
        a = np.asarray(pq_reg["metrics"][metric], dtype=np.float64)
        b = np.asarray(pq_glob["metrics"][metric], dtype=np.float64)
        if len(a) != len(b):
            # align by query id (identical test set, so lengths must match)
            raise ValueError("per-query arrays misaligned between estimators")
        stats[metric] = paired_bootstrap_ci(a, b, n_boot=N_BOOT,
                                            seed=BOOT_SEED)

    seed_summary = {
        "corpus": corpus,
        "seed": int(seed),
        "config": {
            "fit_ratio": FIT_RATIO, "dev_ratio": DEV_RATIO,
            "stratify": STRATIFY, "r_candidates": r_candidates,
            "k_candidates": k_candidates, "r_local_cap": R_LOCAL_CAP,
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
            "regional": {"K": best_K, "r": best_r_regional,
                         "key": best_regional_key},
            "global": {"r": best_r_global},
            "equal_rank_used": int(equal_rank),
            "ranks_differ": bool(best_r_regional != best_r_global),
        },
        "dev_metrics": {
            "centering": centering_dev,
            "global": {str(r): v for r, v in global_dev.items()},
            "regional": {f"K{k}_r{r}": v for (k, r), v in regional_dev.items()},
            "regional_weighted": {f"K{k}_r{r}": v
                                  for (k, r), v in regional_w_dev.items()},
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
        "common_rank_curve": {str(r): v for r, v in curve.items()},
        "paired_stats_regional_minus_global": stats,
        "diagnostics": per_config_diag,
        "gold_stats": gold_stats,
        "runtime": runtime,
    }

    os.makedirs(out_dir, exist_ok=True)
    out_path = os.path.join(out_dir, f"e1_{tag}.json")
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(seed_summary, f, indent=2, ensure_ascii=False,
                  default=_json_default)
    print(f"  seed summary saved to {out_path}")
    return seed_summary


def _json_default(obj):
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, (np.floating,)):
        return float(obj)
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    raise TypeError(f"not JSON serializable: {type(obj)}")


# ============================================================
# CLI
# ============================================================
def parse_args():
    parser = argparse.ArgumentParser(
        description="E1: fixed-final-rank global vs regional projection")
    parser.add_argument("--corpus", choices=sorted(CORPORA) + ["both"],
                        default="both")
    parser.add_argument("--emb-root", default=EMB_ROOT,
                        help="Root directory containing embeddings_* folders")
    parser.add_argument("--out-dir", default="results/e1")
    parser.add_argument("--seeds", type=int, nargs="+", default=SPLIT_SEEDS)
    parser.add_argument("--top-k", type=int, default=1000)
    parser.add_argument("--retrieval-backend", default="numpy")
    parser.add_argument("--block-size", type=int, default=256)
    return parser.parse_args()


def main():
    args = parse_args()
    corpora = (sorted(CORPORA) if args.corpus == "both" else [args.corpus])
    corpora = [c for c in corpora]
    all_summaries = []
    for corpus in corpora:
        emb_dir = (os.path.join(args.emb_root, f"embeddings_{corpus}")
                   if corpus in CORPORA else CORPORA[corpus])
        if not os.path.isdir(emb_dir):
            emb_dir = CORPORA[corpus]
        for seed in args.seeds:
            summary = run_seed(corpus, emb_dir, seed, args.top_k,
                               args.retrieval_backend, args.block_size,
                               args.out_dir)
            all_summaries.append(summary)
    print("\nE1 per-seed runs complete. Aggregate with "
          "e1_matched_rank_report.py once all seeds are finished.")


if __name__ == "__main__":
    main()
