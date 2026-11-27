#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Whitening baseline (Su et al., 2021 — "Whitening Sentence Representations
for Better Semantics and Faster Retrieval", ACL 2021 Findings).

Transform (ZCA whitening):
  x' = (x − μ) @ W,   W = Σ^{−1/2} = U diag(λ^{−1/2}) Uᵀ   where Σ = U diag(λ) Uᵀ
followed by cosine retrieval (retrieve_topk L2-normalizes internally).

Fit-set options (--fit-on):
  both           all skills + TRAIN-split queries only (default; matches the
                 data budget of the calibration method → leakage-free)
  skills         all skill embeddings (unsupervised target-corpus fit)
  train_queries  train-split queries only

Evaluation uses the shared test-query subset (identical to calibration).

Usage:
  python baselines/whitening_baseline.py
  python baselines/whitening_baseline.py --fit-on skills
"""

import argparse
import os
import time

import numpy as np

from common import (add_protocol_args, evaluate_on_test, prepare_protocol,
                    retrieve_topk)


def fit_whitening(fit_emb, verbose=True):
    """Fit ZCA whitening. Returns (mu, W) with W = Σ^{-1/2}."""
    mu = fit_emb.mean(axis=0)
    X = (fit_emb - mu).astype(np.float64)
    cov = X.T @ X / len(X)
    lam, U = np.linalg.eigh(cov)
    lam = np.clip(lam, 1e-12, None)  # numerical safety
    W = U @ np.diag(1.0 / np.sqrt(lam)) @ U.T
    if verbose:
        print(f"  fit on {len(fit_emb)} vectors | "
              f"eigenvalue range [{lam.min():.3e}, {lam.max():.3e}]")
    return mu, W


def main():
    parser = argparse.ArgumentParser(
        description="Whitening baseline (shared test-subset protocol)",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    add_protocol_args(parser)
    parser.add_argument("--fit-on", choices=["both", "skills", "train_queries"],
                        default="both",
                        help="Embeddings used to estimate (mu, W). 'both' = "
                             "all skills + train-split queries (same data "
                             "budget as the calibration method)")
    parser.add_argument("--output", default=None,
                        help="Output JSON path (default: results/Whitening_*.json)")
    args = parser.parse_args()

    print("=" * 78)
    print(f"Whitening baseline  (fit-on={args.fit_on})")
    print("=" * 78)

    # ---- shared protocol (defines the test subset) ----
    protocol = prepare_protocol(args.emb_dir, args.n_clusters,
                                args.train_ratio, args.seed,
                        split_file=getattr(args, "split_file", None))

    skill_emb = protocol["skill_emb"].astype(np.float64)
    query_emb = protocol["query_emb"].astype(np.float64)
    train_idx = protocol["train_idx"]
    test_idx = protocol["test_idx"]

    # ---- fit set ----
    if args.fit_on == "skills":
        fit_emb = skill_emb
    elif args.fit_on == "train_queries":
        fit_emb = query_emb[train_idx]
    else:  # both
        fit_emb = np.vstack([skill_emb, query_emb[train_idx]])

    print(f"\n--- Fitting whitening (fit-on={args.fit_on}, n={len(fit_emb)}) ---")
    t0 = time.time()
    mu, W = fit_whitening(fit_emb)
    print(f"  fit done in {time.time()-t0:.1f}s")

    # ---- transform + retrieve ----
    print("\n--- Transform & retrieve ---")
    t0 = time.time()
    skill_t = (skill_emb - mu) @ W
    query_t = (query_emb - mu) @ W
    rankings = retrieve_topk(query_t[test_idx], skill_t, args.top_k)
    print(f"  done in {time.time()-t0:.1f}s")

    # ---- evaluate on shared test subset ----
    config = {
        "method": "Whitening (ZCA)",
        "fit_on": args.fit_on,
        "n_fit": int(len(fit_emb)),
        "emb_dir": args.emb_dir,
        "n_clusters": args.n_clusters,
        "train_ratio": args.train_ratio,
        "seed": args.seed,
        "top_k": args.top_k,
        "n_skills": int(skill_emb.shape[0]),
        "n_queries_eval": int(len(test_idx)),
        "eval_queries": "shared_test_subset",
    }
    out = args.output or f"results/Whitening_{args.fit_on}.json"
    print(f"\n--- Evaluation (shared test subset: {len(test_idx)} queries) ---")
    evaluate_on_test(rankings, protocol,
                     title=f"Whitening (fit={args.fit_on}) [test subset]",
                     config=config, out_path=out)

    print("\nDone.")


if __name__ == "__main__":
    main()
