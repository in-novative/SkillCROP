#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Dense Pseudo-Relevance Feedback (Rocchio) baseline.

Query expansion in embedding space:
  stage 1: retrieve top-m skills for the (optionally centered) query
  stage 2: q' = normalize(q + beta * mean(D_top-m))
  stage 3: final retrieval with q'

Rocchio relevance feedback: Rocchio (1971). Unsupervised: pseudo top-m
only, no gold labels used. All stages run in centered space
(skill-mean centering). Canonical implementation used for SkillRET
(results/skillret_DensePRF_*.json); on SRA it matches the logged
inline run (logs_scorenorm.txt, R@10 74.35) within 0.25pp (74.56).
Note: per-query expansion DOES change rankings (unlike QB-norm).
"""

import argparse
import time

import numpy as np

from common import add_protocol_args, evaluate_on_test, prepare_protocol
from calibration_pipeline import apply_centering, l2_normalize_rows, retrieve_topk


def main():
    parser = argparse.ArgumentParser(
        description="Dense PRF (Rocchio) baseline",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    add_protocol_args(parser)
    parser.add_argument("--prf-m", type=int, default=3,
                        help="Number of pseudo-relevant skills")
    parser.add_argument("--prf-beta", type=float, default=0.25,
                        help="Expansion weight beta")
    parser.add_argument("--no-centering", action="store_true",
                        help="Skip skill-mean centering before PRF")
    parser.add_argument("--output", default=None,
                        help="Output JSON path")
    args = parser.parse_args()

    print("=" * 78)
    print(f"Dense PRF (m={args.prf_m}, beta={args.prf_beta})")
    print("=" * 78)
    P = prepare_protocol(args.emb_dir, n_clusters=args.n_clusters,
                         train_ratio=args.train_ratio, seed=args.seed,
                           split_file=getattr(args, "split_file", None))
    skill_emb, query_emb = P["skill_emb"], P["query_emb"]
    test_idx = P["test_idx"]

    if not args.no_centering:
        skill_emb, query_emb = apply_centering(skill_emb, query_emb)

    # ---- stage 1: pseudo top-m on TEST queries (unsupervised) ----
    t0 = time.time()
    q_test = query_emb[test_idx]
    stage1 = retrieve_topk(q_test, skill_emb, args.prf_m)      # (n_test, m)
    fb = skill_emb[stage1].mean(axis=1)                         # (n_test, d)
    q_exp = l2_normalize_rows(q_test + args.prf_beta * fb)

    # ---- stage 2: final retrieval ----
    rankings = retrieve_topk(q_exp, skill_emb, args.top_k)
    print(f"  PRF done in {time.time()-t0:.1f}s")

    tag = f"m{args.prf_m}_b{args.prf_beta}"
    out = args.output or f"results/DensePRF_{tag}.json"
    config = {
        "method": f"Dense PRF (Rocchio, m={args.prf_m}, beta={args.prf_beta})",
        "emb_dir": args.emb_dir,
        "n_clusters": args.n_clusters,
        "train_ratio": args.train_ratio,
        "seed": args.seed,
        "top_k": args.top_k,
        "n_skills": skill_emb.shape[0],
        "n_queries_eval": len(test_idx),
        "eval_queries": "shared_test_subset",
        "centering": not args.no_centering,
        "fit": "none (unsupervised pseudo top-m)",
        "prf_m": args.prf_m,
        "prf_beta": args.prf_beta,
    }
    evaluate_on_test(rankings, P, f"Dense PRF ({tag}) [test subset]",
                     config, out)
    print("Done.")


if __name__ == "__main__":
    main()
