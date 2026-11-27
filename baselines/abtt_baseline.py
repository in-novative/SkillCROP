#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
All-but-the-Top baseline (Mu & Viswanath, 2018 — "All-but-the-Top: Simple
and Effective Postprocessing for Word Representations", ACL 2018).

Transform:
  x' = (x − μ) − [(x − μ) U_k] U_kᵀ
i.e. centering + removal of the top-k principal components of the fit-set
covariance, followed by cosine retrieval.

Fit-set options (--fit-on): same as whitening_baseline.py
  both (default) / skills / train_queries

--n-pc accepts a comma-separated sweep (e.g. "1,2,3,5,10"); each setting is
reported separately — no test-side hyperparameter selection.

Usage:
  python baselines/abtt_baseline.py
  python baselines/abtt_baseline.py --n-pc 1,2,3 --fit-on skills
"""

import argparse
import os
import time

import numpy as np

from common import (add_protocol_args, evaluate_on_test, prepare_protocol,
                    retrieve_topk)


def fit_abtt(fit_emb, n_pc, verbose=True):
    """Fit ABTT. Returns (mu, U_k, explained_ratio) with U_k: [D, n_pc]."""
    mu = fit_emb.mean(axis=0)
    X = (fit_emb - mu).astype(np.float64)
    cov = X.T @ X / len(X)
    lam, U = np.linalg.eigh(cov)
    order = np.argsort(lam)[::-1]
    U_k = U[:, order[:n_pc]]
    explained = lam[order[:n_pc]].sum() / lam.sum()
    if verbose:
        print(f"  top-{n_pc} eigenvalues: {lam[order[:n_pc]]} | "
              f"explained variance = {explained*100:.1f}%")
    return mu, U_k, float(explained)


def main():
    parser = argparse.ArgumentParser(
        description="All-but-the-Top baseline (shared test-subset protocol)",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    add_protocol_args(parser)
    parser.add_argument("--n-pc", default="1,2,3,5,10",
                        help="Comma-separated list of PC counts to remove "
                             "(each reported separately)")
    parser.add_argument("--fit-on", choices=["both", "skills", "train_queries"],
                        default="both",
                        help="Embeddings used to estimate (mu, U_k). 'both' = "
                             "all skills + train-split queries (same data "
                             "budget as the calibration method)")
    parser.add_argument("--output", default=None,
                        help="Output JSON path prefix "
                             "(default: results/ABTT_npc*_fit-*.json)")
    args = parser.parse_args()
    n_pc_list = [int(x) for x in args.n_pc.split(",") if x.strip()]

    print("=" * 78)
    print(f"ABTT baseline  (fit-on={args.fit_on}, n_pc={n_pc_list})")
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
    print(f"\n  fit set: {args.fit_on} (n={len(fit_emb)})")

    # shared centered copies (mu is identical for all n_pc values)
    skill_c = skill_emb - fit_emb.mean(axis=0)
    query_c = query_emb - fit_emb.mean(axis=0)
    test_q = query_c[test_idx]

    # ---- sweep over n_pc ----
    base_config = {
        "method": "All-but-the-Top",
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

    for n_pc in n_pc_list:
        print(f"\n--- ABTT n_pc={n_pc} ---")
        t0 = time.time()
        mu, U_k, explained = fit_abtt(fit_emb, n_pc)
        skill_t = skill_c - (skill_c @ U_k) @ U_k.T
        query_t = test_q - (test_q @ U_k) @ U_k.T
        rankings = retrieve_topk(query_t, skill_t, args.top_k)
        print(f"  transform + retrieve done in {time.time()-t0:.1f}s")

        config = dict(base_config, n_pc=n_pc, explained_variance=explained)
        out = args.output or f"results/ABTT_npc{n_pc}_fit-{args.fit_on}.json"
        evaluate_on_test(
            rankings, protocol,
            title=f"ABTT (n_pc={n_pc}, fit={args.fit_on}) [test subset]",
            config=config, out_path=out)

    print("\nDone.")


if __name__ == "__main__":
    main()
