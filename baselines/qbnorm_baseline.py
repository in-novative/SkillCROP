#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
QB-norm baseline (Bogolin et al., 2022 — "Cross Modal Retrieval with
Querybank Normalisation", CVPR 2022, arXiv:2112.12777).

Per-query score normalization against an anchor set A (query-basis norm):

  s'(q, d) = s(q, d) / mean_{w∈A} s(q, w)

The anchor set is a random subsample of the CORPUS (skills), not queries.
Each query's raw cosine scores are divided by the average score it gives
to the anchors — removing the query-dependent score scale that varies
with the query's region in embedding space.

Fit-set options (--fit-on):
  skills            anchors sampled from the whole skill corpus
                    (unsupervised, no queries involved; default)
  train_queries     anchors = train-split queries instead (score columns
                    are query vectors; tests anchor-space sensitivity)

Note: original paper samples anchors from a large unlabelled collection
of the corpus side. 'skills' matches that setting.

EMPIRICAL NOTE (verified on this benchmark): m(q) is a per-query positive
constant, so dividing all candidate scores of a query by m(q) provably
does NOT change that query's ranking — QB-norm reproduces Raw-Dense
metrics bit-identically here (confirmed at n_anchors 3000 and 8000).
Per-query score calibration only matters when scores must be compared
ACROSS queries (fusion, reranking pipelines, thresholding). Together with
the equivalent finding for CSLS's r_q term, this shows score-level
per-query calibration cannot move per-query ranking metrics; only
document-side hubness correction (CSLS's r_s) or geometry-level
transforms (centering / our projection) can.

Usage:
  python baselines/qbnorm_baseline.py
  python baselines/qbnorm_baseline.py --n-anchors 5000 --fit-on skills
"""

import argparse
import time

import numpy as np

from common import (add_protocol_args, evaluate_on_test, prepare_protocol)
from calibration_pipeline import l2_normalize_rows


def main():
    parser = argparse.ArgumentParser(
        description="QB-norm baseline (shared test-subset protocol)",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    add_protocol_args(parser)
    parser.add_argument("--n-anchors", type=int, default=3000,
                        help="Anchor-set size (paper uses several thousand)")
    parser.add_argument("--fit-on", choices=["skills", "train_queries"],
                        default="skills",
                        help="Anchor source: skill corpus (paper setting) "
                             "or train queries")
    parser.add_argument("--anchor-seed", type=int, default=0)
    parser.add_argument("--output", default=None,
                        help="Output JSON path (default: results/QBnorm_*.json)")
    args = parser.parse_args()

    print("=" * 78)
    print(f"QB-norm baseline  (n_anchors={args.n_anchors}, "
          f"fit-on={args.fit_on})")
    print("=" * 78)

    # ---- shared protocol ----
    protocol = prepare_protocol(args.emb_dir, args.n_clusters,
                                args.train_ratio, args.seed,
                        split_file=getattr(args, "split_file", None))
    train_idx = protocol["train_idx"]
    test_idx = protocol["test_idx"]

    skill_emb = l2_normalize_rows(protocol["skill_emb"].astype(np.float64))
    query_emb = l2_normalize_rows(protocol["query_emb"].astype(np.float64))

    # ---- anchor set ----
    rng = np.random.RandomState(args.anchor_seed)
    if args.fit_on == "skills":
        anchor_idx = rng.choice(skill_emb.shape[0], args.n_anchors,
                                replace=False)
        A = skill_emb[anchor_idx]              # [n_a, D] corpus-side anchors
    else:
        anchor_idx = rng.choice(len(train_idx), args.n_anchors,
                                replace=False)
        A = query_emb[train_idx[anchor_idx]]   # query-side anchors

    print(f"\n--- Anchor set: {A.shape[0]} anchors "
          f"({args.fit_on}) ---")

    # ---- QB-norm scoring ----
    print(f"\n--- QB-norm retrieval (top-{args.top_k}) ---")
    t0 = time.time()
    q_test = query_emb[test_idx]
    # per-query anchor mean score:  m(q) = mean_w∈A s(q, w)
    anchor_means = (q_test @ A.T).mean(axis=1)         # [Q]
    print(f"  anchor mean scores: mean={anchor_means.mean():.4f}, "
          f"std={anchor_means.std():.4f}, "
          f"range=[{anchor_means.min():.4f}, {anchor_means.max():.4f}]")

    # score = s(q,d) / m(q);  top-k over all skills
    n_skills = skill_emb.shape[0]
    k = min(args.top_k, n_skills)
    rankings = np.empty((len(test_idx), k), dtype=np.int64)
    step = 256
    for start in range(0, len(test_idx), step):
        end = min(start + step, len(test_idx))
        sims = q_test[start:end] @ skill_emb.T         # [b, N]
        scores = sims / anchor_means[start:end, None]
        part = np.argpartition(-scores, k - 1, axis=1)[:, :k]
        row = np.arange(end - start)[:, None]
        order = np.argsort(-scores[row, part], axis=1)
        rankings[start:end] = part[row, order]
    print(f"  done in {time.time()-t0:.1f}s")

    # ---- evaluate ----
    config = {
        "method": "QB-norm",
        "n_anchors": args.n_anchors,
        "fit_on": args.fit_on,
        "anchor_seed": args.anchor_seed,
        "emb_dir": args.emb_dir,
        "n_clusters": args.n_clusters,
        "train_ratio": args.train_ratio,
        "seed": args.seed,
        "top_k": args.top_k,
        "n_queries_eval": int(len(test_idx)),
        "eval_queries": "shared_test_subset",
    }
    tag = f"{args.n_anchors}_{args.fit_on}"
    out = args.output or f"results/QBnorm_{tag}.json"
    print(f"\n--- Evaluation (shared test subset: {len(test_idx)} queries) ---")
    evaluate_on_test(rankings, protocol,
                     title=f"QB-norm (anchors={args.n_anchors} "
                           f"from {args.fit_on}) [test subset]",
                     config=config, out_path=out)

    print("\nDone.")


if __name__ == "__main__":
    main()
