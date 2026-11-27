#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
CSLS baseline (Conneau et al., 2018 — "Word Translation Without Parallel
Data", ICLR 2018), applied to query→skill retrieval.

Score:
  CSLS(q, d) = 2·cos(q, d) − r_q(q) − r_s(d)

  r_s(d) : mean cosine similarity of skill d to its K nearest SKILLS
           (over the whole skill corpus — unsupervised, leakage-free)
  r_q(q) : mean cosine similarity of query q to its K nearest queries
           in the neighbor pool (see --query-pool)

CSLS is the canonical training-free *scoring-level* correction for
cross-view retrieval: it penalizes hub skills that lie close to many
skills (r_s) and queries sitting in dense query regions (r_q). This is
the closest published "neighbor-statistics" counterpart to our
geometry-level calibration.

Leakage control (--query-pool):
  train  neighbor pool = TRAIN-split queries only (default; same data
         budget as the calibration method, strictly inductive)
  all    neighbor pool = all 5400 queries, self excluded (transductive
         variant, uses the test-query distribution itself)

EMPIRICAL NOTE (verified on this benchmark): the r_q term is a per-query
constant w.r.t. the candidate skills, so it provably does NOT change the
per-query ranking — pool 'train' and 'all' yield bit-identical rankings.
For one-directional retrieval, CSLS therefore reduces to a skill-side
hubness correction:  score ∝ 2·cos(q,d) − r_s(d).  The query-side term
only matters in the original bidirectional word-translation setting
(mutual nearest-neighbor matching). The --query-pool option is kept to
make this verifiable.

Variants:
  --centered   apply the global skill-mean centering before cosine
               (composes CSLS with the first step of our method)

Usage:
  python baselines/csls_baseline.py
  python baselines/csls_baseline.py --n-neighbors 5
  python baselines/csls_baseline.py --query-pool all --centered
"""

import argparse
import time

import numpy as np

from common import add_protocol_args, evaluate_on_test, prepare_protocol
from calibration_pipeline import apply_centering, l2_normalize_rows


def knn_mean_sim(X, k, pool=None, self_cols=None, chunk=2048):
    """Mean cosine similarity of each row of X to its k nearest neighbors
    in `pool` (default: pool = X).

    X: [N, D] L2-normalized; pool: [M, D] L2-normalized.
    self_cols: for each row of X, the column index of that row itself in
    pool (masked out, since self-similarity is trivially 1 and carries no
    hubness information), or None when X ∩ pool = ∅.
    Returns r: [N] float32.
    """
    if pool is None:
        pool = X
        self_cols = np.arange(len(X)) if self_cols is None else self_cols
    n = len(X)
    r = np.empty(n, dtype=np.float32)
    for start in range(0, n, chunk):
        end = min(start + chunk, n)
        sim = X[start:end] @ pool.T               # [chunk, M]
        if self_cols is not None:
            sim[np.arange(end - start), self_cols[start:end]] = -np.inf
        # top-k largest similarities
        kk = min(k, sim.shape[1])
        part = np.partition(sim, -kk, axis=1)[:, -kk:]
        r[start:end] = part.mean(axis=1)
    return r


def csls_topk(query_emb, skill_emb, r_q, r_s, top_k, chunk=256):
    """CSLS scoring + top-k retrieval.

    query_emb: [Q, D] L2-normalized; skill_emb: [N, D] L2-normalized.
    r_q: [Q]; r_s: [N].
    Returns rankings [Q, top_k] of skill row-indices.
    """
    Q = query_emb.shape[0]
    n_skills = skill_emb.shape[0]
    k = min(top_k, n_skills)
    rankings = np.empty((Q, k), dtype=np.int64)
    for start in range(0, Q, chunk):
        end = min(start + chunk, Q)
        # score = 2·cos − r_q(i) − r_s(d)  (constant per row / per column)
        scores = 2.0 * (query_emb[start:end] @ skill_emb.T)
        scores -= r_q[start:end, None]
        scores -= r_s[None, :]
        part = np.argpartition(-scores, k - 1, axis=1)[:, :k]
        row = np.arange(end - start)[:, None]
        order = np.argsort(-scores[row, part], axis=1)
        rankings[start:end] = part[row, order]
    return rankings


def main():
    parser = argparse.ArgumentParser(
        description="CSLS baseline (shared test-subset protocol)",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    add_protocol_args(parser)
    parser.add_argument("--n-neighbors", type=int, default=10,
                        help="K nearest neighbors for both r_q and r_s "
                             "(original paper default: 10)")
    parser.add_argument("--query-pool", choices=["train", "all"],
                        default="train",
                        help="Query neighbor pool for r_q. 'train' = "
                             "leakage-free (same budget as calibration); "
                             "'all' = transductive variant")
    parser.add_argument("--centered", action="store_true",
                        help="Apply global skill-mean centering before "
                             "cosine (compose CSLS with our step 1)")
    parser.add_argument("--output", default=None,
                        help="Output JSON path (default: results/CSLS_*.json)")
    args = parser.parse_args()

    print("=" * 78)
    print(f"CSLS baseline  (K={args.n_neighbors}, "
          f"query-pool={args.query_pool}, centered={args.centered})")
    print("=" * 78)

    # ---- shared protocol (defines the test subset) ----
    protocol = prepare_protocol(args.emb_dir, args.n_clusters,
                                args.train_ratio, args.seed,
                        split_file=getattr(args, "split_file", None))
    train_idx = protocol["train_idx"]
    test_idx = protocol["test_idx"]

    # ---- embeddings (float32, explicitly L2-normalized for cosine) ----
    skill_emb = protocol["skill_emb"].astype(np.float32)
    query_emb = protocol["query_emb"].astype(np.float32)
    if args.centered:
        skill_c, query_c = apply_centering(
            protocol["skill_emb"], protocol["query_emb"])
        skill_emb = l2_normalize_rows(skill_c).astype(np.float32)
        query_emb = l2_normalize_rows(query_c).astype(np.float32)
        print("  applied skill-mean centering + re-normalization")
    else:
        skill_emb = l2_normalize_rows(skill_emb)
        query_emb = l2_normalize_rows(query_emb)

    # ---- r_s: skill-side hubness penalty (all skills, unsupervised) ----
    print(f"\n--- Computing r_s over {skill_emb.shape[0]} skills "
          f"(K={args.n_neighbors}) ---")
    t0 = time.time()
    r_s = knn_mean_sim(skill_emb, args.n_neighbors)   # pool=X, self excluded
    print(f"  done in {time.time()-t0:.1f}s | "
          f"mean r_s={r_s.mean():.4f}, std={r_s.std():.4f}")

    # ---- r_q: query-side density penalty ----
    if args.query_pool == "train":
        pool = query_emb[train_idx]
        print(f"\n--- Computing r_q vs TRAIN pool "
              f"({len(train_idx)} queries, K={args.n_neighbors}) ---")
        r_q = knn_mean_sim(query_emb[test_idx], args.n_neighbors, pool=pool)
    else:
        print(f"\n--- Computing r_q vs ALL-pool transductively "
              f"({len(query_emb)} queries, K={args.n_neighbors}) ---")
        r_q = knn_mean_sim(query_emb[test_idx], args.n_neighbors,
                           pool=query_emb, self_cols=test_idx)
    print(f"  mean r_q={r_q.mean():.4f}, std={r_q.std():.4f}")

    # ---- CSLS retrieval on the shared test subset ----
    print(f"\n--- CSLS retrieval (top-{args.top_k}) ---")
    t0 = time.time()
    rankings = csls_topk(query_emb[test_idx], skill_emb, r_q, r_s,
                         args.top_k)
    print(f"  done in {time.time()-t0:.1f}s")

    # ---- evaluate ----
    tag = f"k{args.n_neighbors}_pool-{args.query_pool}" \
          + ("_centered" if args.centered else "")
    config = {
        "method": "CSLS",
        "n_neighbors": args.n_neighbors,
        "query_pool": args.query_pool,
        "centered": bool(args.centered),
        "emb_dir": args.emb_dir,
        "n_clusters": args.n_clusters,
        "train_ratio": args.train_ratio,
        "seed": args.seed,
        "top_k": args.top_k,
        "n_skills": int(skill_emb.shape[0]),
        "n_queries_eval": int(len(test_idx)),
        "eval_queries": "shared_test_subset",
    }
    out = args.output or f"results/CSLS_{tag}.json"
    print(f"\n--- Evaluation (shared test subset: {len(test_idx)} queries) ---")
    evaluate_on_test(rankings, protocol,
                     title=f"CSLS (K={args.n_neighbors}, "
                           f"pool={args.query_pool}, "
                           f"centered={args.centered}) [test subset]",
                     config=config, out_path=out)

    print("\nDone.")


if __name__ == "__main__":
    main()
