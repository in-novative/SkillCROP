#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Mean-offset direction removal (1-D) baseline.

Removes the single global cross-view offset direction  δ = μ_q − μ_s
(query mean minus skill mean) from both sides by rank-1 projection:

  P = I − δ̂δ̂ᵀ,     x' = P x   (both queries and skills), cosine retrieval

Two variants (--variant):
  plain         project the raw embeddings (default). Reproduces
                results/OffsetRemoval_both.json (SRA, R@10 57.78) and
                results/skillret_OffsetRemoval_both.json.
  center_first  subtract μ_s first, then project the centered embeddings
                (δ̂ still estimated on the raw embeddings). Reproduces
                results/OffsetRemoval_rank1.json (SRA, R@10 66.61) and
                results/skillret_OffsetRemoval_rank1.json.

This is the no-clustering, single-direction (1-D) special case of our
method: it isolates the contribution of (K-Means clustering + per-domain
residual PCA + union) over a plain "remove the average shift" transform.

Fit-set options (--fit-on), mirroring whitening_baseline.py:
  both           μ_q from TRAIN-split queries, μ_s from all skills
                 (default; same data budget as the calibration method)
  all_queries    μ_q from all queries (transductive, uses test queries)
  train_queries  δ estimated from TRAIN queries vs all skills
  skills         not applicable (needs both views) — kept for symmetry

Embeddings are L2 re-normalized after projection (cosine retrieval).
"""

import argparse
import time

import numpy as np

from common import add_protocol_args, evaluate_on_test, prepare_protocol
from calibration_pipeline import l2_normalize_rows


def main():
    parser = argparse.ArgumentParser(
        description="Mean-offset direction removal (1-D) baseline",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    add_protocol_args(parser)
    parser.add_argument("--fit-on", choices=["both", "all_queries",
                                             "train_queries"],
                        default="both",
                        help="Where μ_q is estimated from. 'both' = train "
                             "queries (leakage-free, matches calibration "
                             "budget); 'all_queries' = transductive")
    parser.add_argument("--variant", choices=["plain", "center_first"],
                        default="plain",
                        help="plain = project raw embeddings; "
                             "center_first = center (μ_s) then project")
    parser.add_argument("--output", default=None,
                        help="Output JSON path "
                             "(default: results/OffsetRemoval_<fit>.json or "
                             "results/OffsetRemoval_rank1.json for "
                             "center_first)")
    args = parser.parse_args()

    print("=" * 78)
    print(f"Mean-offset direction removal (1-D)  (fit-on={args.fit_on}, "
          f"variant={args.variant})")
    print("=" * 78)

    # ---- shared protocol ----
    protocol = prepare_protocol(args.emb_dir, args.n_clusters,
                                args.train_ratio, args.seed,
                        split_file=getattr(args, "split_file", None))
    train_idx = protocol["train_idx"]
    test_idx = protocol["test_idx"]

    skill_emb = protocol["skill_emb"].astype(np.float64)
    query_emb = protocol["query_emb"].astype(np.float64)

    # ---- estimate offset direction δ ----
    mu_s = skill_emb.mean(axis=0)
    if args.fit_on == "all_queries":
        mu_q = query_emb.mean(axis=0)
    else:  # both / train_queries: train queries only
        mu_q = query_emb[train_idx].mean(axis=0)
    delta = mu_q - mu_s
    delta_hat = delta / np.linalg.norm(delta)

    print(f"\n--- Offset direction ---")
    print(f"  |δ| = {np.linalg.norm(delta):.6f}")
    print(f"  cos(δ, μ_s) = {delta_hat @ (mu_s / max(np.linalg.norm(mu_s), 1e-12)):.4f}")

    # ---- projection ----
    if args.variant == "center_first":
        print("\n--- Center (μ_s) + project (P = I − δ̂δ̂ᵀ) ---")
        t0 = time.time()
        skill_emb = skill_emb - mu_s
        query_emb = query_emb - mu_s
    else:
        print("\n--- Projecting raw embeddings (P = I − δ̂δ̂ᵀ) ---")
        t0 = time.time()
    skill_t = l2_normalize_rows(skill_emb - (skill_emb @ delta_hat)[:, None] * delta_hat)
    query_t = l2_normalize_rows(query_emb - (query_emb @ delta_hat)[:, None] * delta_hat)
    print(f"  done in {time.time()-t0:.1f}s")

    # ---- retrieve ----
    from common import retrieve_topk
    print(f"\n--- Retrieval (top-{args.top_k}) ---")
    t0 = time.time()
    rankings = retrieve_topk(query_t[test_idx], skill_t, args.top_k)
    print(f"  done in {time.time()-t0:.1f}s")

    # ---- evaluate ----
    config = {
        "method": ("Mean-offset removal (1-D, center then project)"
                   if args.variant == "center_first"
                   else "Mean-offset removal (1-D)"),
        "variant": args.variant,
        "fit_on": args.fit_on,
        "offset_norm": float(np.linalg.norm(delta)),
        "emb_dir": args.emb_dir,
        "n_clusters": args.n_clusters,
        "train_ratio": args.train_ratio,
        "seed": args.seed,
        "top_k": args.top_k,
    }
    out = args.output or (
        "results/OffsetRemoval_rank1.json"
        if args.variant == "center_first"
        else f"results/OffsetRemoval_{args.fit_on}.json")
    print(f"\n--- Evaluation (shared test subset: {len(test_idx)} queries) ---")
    evaluate_on_test(rankings, protocol,
                     title=f"Mean-offset removal 1-D (fit={args.fit_on}) "
                           f"[test subset]",
                     config=config, out_path=out)

    print("\nDone.")


if __name__ == "__main__":
    main()
