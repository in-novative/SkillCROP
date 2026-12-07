#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
E7 (canonical): pseudo-pair mechanism validation.

Validates that SkillDOC's gains come from query-skill residual geometry
rather than generic low-rank removal. All variants fit on TRAIN queries of
the canonical split only, share the locked K/R (dev-selected for the main
method), and are evaluated once on the fixed TEST split.

Variants
--------
  pseudo_top1        : main method (reference; must reproduce canonical)
  pseudo_topm_{m}    : residuals to top-m pseudo skills, m in {3,5,10}
  mutual_nn          : keep (q,s) only if s=top1(q) AND q=top1(s)
  margin_med         : keep pairs with top1-top2 margin > cluster median
  conf_weight        : weight residuals by top-1 similarity (weighted PCA)
  random_match       : anchors replaced by uniformly random skills
                       (same pair count as pseudo_top1)
  random_dirs        : random orthonormal basis of the same total rank K*R
  skill_pca_KR       : top K*R PCs of the skill covariance (skill-only;
                       ABTT-style control at matched removed dimension)
  gold_anchor        : oracle anchors = most similar gold skill (upper bound)

Variant hyperparameters (m, median threshold) are fixed a priori and the
full grid is reported - no dev/test selection.

Diagnostics
-----------
  pseudo top-1 hit rate (train, overall + per cluster), mean top1-top2
  margin, per-cluster captured eigenvalue energy, and principal angles
  between the pseudo-top1 subspace and the gold-anchor / random subspaces.

Usage:
  python -m experiments.canonical_mechanism --dataset sra
  python -m experiments.canonical_mechanism --dataset skillret
"""

import argparse
import contextlib
import io
import json
import os
import time

import numpy as np

from calibration_pipeline import (
    build_gold_sets, evaluate_retrieval, fit_query_clusters,
    l2_normalize_rows, load_embeddings, retrieve_topk,
)

DATASETS = {
    "sra": {"emb_dir": "embeddings_sra",
            "split": "splits/sra_canonical.json",
            "canonical": "results/canonical_sra.json",
            "label": "SRA-Bench"},
    "skillret": {"emb_dir": "embeddings_skillret",
                 "split": "splits/skillret_canonical.json",
                 "canonical": "results/canonical_skillret.json",
                 "label": "SkillRet"},
}
SEED = 42
TOP_K = 1000
TOPM_VALUES = (3, 5, 10)
METRICS = ("MAP", "MRR@10", "R@1", "R@10", "R@50", "nDCG@10")


def union_orthonormalize(Vcs):
    V_all = np.hstack(Vcs)
    U, sv, _ = np.linalg.svd(V_all, full_matrices=False)
    keep = sv > max(np.finfo(np.float32).eps * max(V_all.shape)
                    * (sv[0] if len(sv) else 0.0), 1e-7)
    return U[:, keep]


def principal_angles(Va, Vb):
    """Principal angles (degrees) between two subspaces of equal dim."""
    s = np.linalg.svd(Va.T @ Vb, compute_uv=False)
    return np.degrees(np.arccos(np.clip(s, -1.0, 1.0)))


def fit_variant(skill_c, query_c, train_idx, labels, K, rank, variant,
                gold_sets, rng):
    """Fit one variant; returns (V, diagnostics dict)."""
    s_norm = l2_normalize_rows(skill_c.astype(np.float32))
    Vcs, diags = [], []
    hit_rates, margins = [], []
    for c in range(K):
        members = train_idx[labels[train_idx] == c]
        if len(members) < rank + 2:
            continue
        q_tr = query_c[members]
        qn = l2_normalize_rows(q_tr.astype(np.float32))
        sims = qn @ s_norm.T                     # [n_m, n_skills]
        m_eff = min(TOPM_VALUES[-1], sims.shape[1])
        part = np.argpartition(-sims, m_eff - 1, axis=1)[:, :m_eff]
        row = np.arange(len(members))[:, None]
        order = np.argsort(-sims[row, part], axis=1)
        topm = part[row, order]                  # [n_m, m_eff] sorted
        top1 = topm[:, 0]
        s1 = np.take_along_axis(sims, topm[:, :2], axis=1)
        margins.append(float((s1[:, 0] - s1[:, 1]).mean()))
        hit = float(np.mean([top1[i] in gold_sets[members[i]]
                             for i in range(len(members))]))
        hit_rates.append(hit)

        # ---- anchor/weight selection per variant ----
        weights = None
        if variant.startswith("pseudo_topm_"):
            m = int(variant.rsplit("_", 1)[1])
            anchors = topm[:, :m].reshape(-1)          # n_m * m anchors
            q_rows = np.repeat(np.arange(len(members)), m)
        else:
            anchors = top1.copy()
            q_rows = np.arange(len(members))
            keep = np.ones(len(members), dtype=bool)
            if variant == "mutual_nn":
                top_q = np.argmax(sims.T, axis=1)      # skill -> local query
                keep = top_q[top1] == np.arange(len(members))
            elif variant == "margin_med":
                mg = s1[:, 0] - s1[:, 1]
                keep = mg > np.median(mg)
            elif variant == "conf_weight":
                weights = np.clip(s1[:, 0], 0.0, None)
            elif variant == "random_match":
                anchors = rng.integers(0, skill_c.shape[0],
                                       size=len(members))
            elif variant == "gold_anchor":
                keep = np.zeros(len(members), dtype=bool)
                for i, qi in enumerate(members):
                    g = gold_sets[qi]
                    if g:
                        g_arr = np.array(sorted(g))
                        anchors[i] = g_arr[np.argmax(sims[i, g_arr])]
                        keep[i] = True
            anchors, q_rows = anchors[keep], q_rows[keep]
            if weights is not None:
                weights = weights[keep]

        if len(anchors) < rank + 1:
            continue
        resid = q_tr[q_rows] - skill_c[anchors]
        if weights is not None:
            resid = resid * np.sqrt(weights)[:, None]
        _, _, Vt = np.linalg.svd(resid, full_matrices=False)
        Vcs.append(Vt[:rank].T)
        cov = resid.T @ resid / len(resid)
        evals = np.sort(np.linalg.eigvalsh(cov))[::-1]
        diags.append({"cluster": int(c), "n_pairs": int(len(anchors)),
                      "pseudo_top1_hit_rate": hit,
                      "captured_energy_ratio":
                          float(evals[:rank].sum()
                                / max(np.trace(cov), 1e-12))})
    if not Vcs:
        return None, {}
    V = union_orthonormalize(Vcs)
    return V, {"per_cluster": diags,
               "pseudo_top1_hit_rate_overall":
                   float(np.mean(hit_rates)) if hit_rates else None,
               "mean_top1_top2_margin":
                   float(np.mean(margins)) if margins else None}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", choices=sorted(DATASETS), default="sra")
    args = parser.parse_args()
    spec = DATASETS[args.dataset]

    skill_emb, query_emb, skill_ids, query_meta = \
        load_embeddings(spec["emb_dir"])
    gold_sets, ds_labels = build_gold_sets(query_meta, skill_ids)
    with open(spec["split"]) as f:
        manifest = json.load(f)
    with open(spec["canonical"]) as f:
        canon = json.load(f)
    cfg = canon["test_results"]["SkillDOC"]["config"]
    K, rank = cfg["K"], cfg["proj_rank"]

    train_idx = np.array(manifest["train_indices"])
    test_idx = np.array(manifest["test_indices"])
    test_qids = [manifest["query_ids"][i] for i in test_idx]
    test_gold = [gold_sets[i] for i in test_idx]
    test_ds = [ds_labels[i] for i in test_idx]

    mu_s = skill_emb.mean(axis=0).astype(np.float64)
    skill_c = (skill_emb - mu_s).astype(np.float64)
    query_c = (query_emb - mu_s).astype(np.float64)

    with contextlib.redirect_stdout(io.StringIO()):
        labels, _ = fit_query_clusters(query_c, train_idx, K, SEED)

    variants = (["pseudo_top1"]
                + [f"pseudo_topm_{m}" for m in TOPM_VALUES]
                + ["mutual_nn", "margin_med", "conf_weight",
                   "random_match", "random_dirs", "skill_pca_KR",
                   "gold_anchor"])

    results = {}
    V_cache = {}
    rng = np.random.default_rng(SEED)
    for v in variants:
        t0 = time.time()
        if v == "random_dirs":
            G = rng.standard_normal((skill_c.shape[1], K * rank))
            V, _ = np.linalg.qr(G)
            V, diag = V[:, :K * rank], {}
        elif v == "skill_pca_KR":
            cov = skill_c.T @ skill_c / len(skill_c)
            evals, evecs = np.linalg.eigh(cov)
            V = evecs[:, np.argsort(evals)[::-1][:K * rank]]
            diag = {"skill_pca_top_eigenvalues":
                    [float(x) for x in np.sort(evals)[::-1][:5]]}
        else:
            V, diag = fit_variant(skill_c, query_c, train_idx, labels,
                                  K, rank, v, gold_sets,
                                  np.random.default_rng(SEED))
        if V is None:
            print(f"  [{v}] skipped (no valid cluster)")
            continue
        V_cache[v] = V
        rk = retrieve_topk(query_c[test_idx] - (query_c[test_idx] @ V) @ V.T,
                           skill_c - (skill_c @ V) @ V.T, TOP_K)
        full = evaluate_retrieval(rk, test_gold, test_ds,
                                  query_ids=test_qids,
                                  include_macro_dataset=True)
        m = full["OVERALL"]
        results[v] = {
            "category": "mechanism_validation",
            "config": {"K": K, "rank": rank, "seed": SEED,
                       "variant_hyperparams_fixed_a_priori": True},
            "metrics": {k: m[k] for k in METRICS},
            "macro_R@10": full["MACRO_DATASET"]["R@10"],
            "diagnostics": diag,
        }
        print(f"  [{v:<15}] {time.time()-t0:6.1f}s R@10={m['R@10']*100:6.2f} "
              f"MAP={m['MAP']*100:6.2f} R@1={m['R@1']*100:6.2f} "
              f"macro={results[v]['macro_R@10']*100:6.2f}")

    # ---- subspace alignment diagnostics ----
    angles = {}
    if "pseudo_top1" in V_cache:
        ref = V_cache["pseudo_top1"]
        for other in ("gold_anchor", "random_dirs", "skill_pca_KR"):
            if other in V_cache:
                a = principal_angles(ref, V_cache[other])
                angles[f"pseudo_top1_vs_{other}"] = {
                    "mean_deg": float(a.mean()),
                    "min_deg": float(a.min()),
                    "max_deg": float(a.max()),
                }
        d = results["pseudo_top1"]["diagnostics"]
        print(f"\n  pseudo top-1 hit rate (train, overall): "
              f"{d['pseudo_top1_hit_rate_overall']*100:.2f}")
        for name, a in angles.items():
            print(f"  angles {name}: mean={a['mean_deg']:.1f} "
                  f"min={a['min_deg']:.1f} max={a['max_deg']:.1f}")

    output = {
        "experiment": "E7 pseudo-pair mechanism validation (canonical)",
        "dataset": spec["label"],
        "split_manifest": os.path.abspath(spec["split"]),
        "locked_config": {"K": K, "rank": rank, "seed": SEED},
        "selection_rule": "K/R locked from main-method dev selection; "
                          "variant hyperparameters fixed a priori, full "
                          "grid reported, no selection",
        "subspace_angles_deg": angles,
        "test_results": results,
    }
    out_path = f"results/mechanism_{args.dataset}.json"
    with open(out_path, "w") as f:
        json.dump(output, f, indent=1)
    print(f"\nSaved to {out_path}")


if __name__ == "__main__":
    main()
