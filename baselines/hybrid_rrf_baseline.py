#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Hybrid retrieval baseline: Reciprocal-Rank-Fusion (RRF) of BM25 and raw dense.

  RRF score(d | q) = Σ_{lists} 1 / (rrf_k + rank_list(d | q))

Dense side: the ORIGINAL (raw) embedding vectors exactly as exported by the
encoder -- no centering, no calibration, no low-rank projection. The dense
ranking and the BM25 ranking are each computed to depth --top-k on the shared
test subset, then fused per query.

Neither side has a fitting step (raw embeddings + BM25), so there is no
leakage concern.

Usage:
  python baselines/hybrid_rrf_baseline.py \
      --emb-dir embeddings_sra --split-file results/e2e/split.json
  python baselines/hybrid_rrf_baseline.py \
      --emb-dir embeddings_skillret \
      --split-file splits/skillret_canonical.json
"""

import argparse
import json
import os
import time

import numpy as np

from bm25_baseline import (build_bm25_matrix, build_query_matrix, bm25_topk)
from calibration_pipeline import retrieve_topk
from common import (add_protocol_args, evaluate_on_test, prepare_protocol)


def rrf_fuse(rank_lists, rrf_k, top_k):
    """Fuse multiple ranking lists per query with RRF.

    Args:
        rank_lists: list of [N_test, depth] int arrays (skill row-indices)
    Returns:
        [N_test, top_k] fused rankings
    """
    n_q = rank_lists[0].shape[0]
    depth = rank_lists[0].shape[1]
    n_docs = int(max(r.max() for r in rank_lists)) + 1
    inv = 1.0 / (rrf_k + np.arange(1, depth + 1, dtype=np.float64))  # [depth]

    fused = np.empty((n_q, top_k), dtype=np.int64)
    scores = np.empty(n_docs, dtype=np.float64)
    for q in range(n_q):
        scores[:] = 0.0
        for rk in rank_lists:
            np.add.at(scores, rk[q], inv[:len(rk[q])])
        # top-k of accumulated RRF scores
        if top_k < n_docs:
            part = np.argpartition(-scores, top_k - 1)[:top_k]
            fused[q] = part[np.argsort(-scores[part])]
        else:
            fused[q] = np.argsort(-scores)[:top_k]
    return fused


def main():
    parser = argparse.ArgumentParser(
        description="Hybrid BM25 + Raw-Dense RRF baseline "
                    "(shared test-subset protocol)",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    add_protocol_args(parser)
    parser.add_argument("--rrf-k", type=float, default=60.0,
                        help="RRF smoothing constant k")
    parser.add_argument("--k1", type=float, default=1.5)
    parser.add_argument("--b", type=float, default=0.75)
    parser.add_argument("--output", default=None,
                        help="Output JSON path "
                             "(default: results/HybridRRF_rawdense.json)")
    args = parser.parse_args()

    print("=" * 78)
    print(f"Hybrid RRF baseline  (raw dense + BM25, rrf_k={args.rrf_k})")
    print("=" * 78)

    # ---- shared protocol (defines the test subset) ----
    protocol = prepare_protocol(args.emb_dir, args.n_clusters,
                                args.train_ratio, args.seed,
                        split_file=getattr(args, "split_file", None))
    test_idx = protocol["test_idx"]
    test_queries = [protocol["query_meta"][i]["question"] for i in test_idx]

    # ---- raw dense rankings (test subset; embeddings as-is) ----
    print(f"\n--- Raw dense rankings on test subset "
          f"({len(test_idx)} queries) ---")
    t0 = time.time()
    d_rank = retrieve_topk(protocol["query_emb"][test_idx],
                           protocol["skill_emb"], args.top_k)
    print(f"  done in {time.time()-t0:.1f}s | shape={d_rank.shape}")

    # ---- BM25 rankings (test subset; no fitting, no leakage) ----
    texts_path = os.path.join(args.emb_dir, "skill_texts.json")
    print(f"\nLoading skill texts from {texts_path} ...")
    with open(texts_path, "r", encoding="utf-8") as f:
        skill_texts = json.load(f)
    print("\n--- Building BM25 index ---")
    W, vocab = build_bm25_matrix(skill_texts, k1=args.k1, b=args.b)
    del skill_texts
    print(f"\n--- BM25 scoring ({len(test_queries)} test queries) ---")
    Q = build_query_matrix(test_queries, vocab)
    t0 = time.time()
    b_rank = bm25_topk(W, Q, args.top_k)
    print(f"  done in {time.time()-t0:.1f}s | shape={b_rank.shape}")

    # ---- RRF fusion ----
    print(f"\n--- RRF fusion (rrf_k={args.rrf_k}) ---")
    t0 = time.time()
    fused = rrf_fuse([d_rank, b_rank], args.rrf_k, args.top_k)
    print(f"  fused {fused.shape[0]} queries in {time.time()-t0:.1f}s")

    # ---- evaluate ----
    config = {
        "method": "Hybrid RRF (BM25 + Raw Dense)",
        "dense_variant": "raw",
        "rrf_k": args.rrf_k,
        "bm25_k1": args.k1,
        "bm25_b": args.b,
        "emb_dir": args.emb_dir,
        "n_clusters": args.n_clusters,
        "train_ratio": args.train_ratio,
        "seed": args.seed,
        "top_k": args.top_k,
        "n_skills": int(W.shape[0]),
        "n_queries_eval": int(len(test_idx)),
        "eval_queries": "shared_test_subset",
    }
    out = args.output or "results/HybridRRF_rawdense.json"
    print(f"\n--- Evaluation (shared test subset: {len(test_idx)} queries) ---")
    evaluate_on_test(fused, protocol,
                     title="Hybrid RRF: BM25 + Raw Dense [test subset]",
                     config=config, out_path=out)

    print("\nDone.")


if __name__ == "__main__":
    main()
