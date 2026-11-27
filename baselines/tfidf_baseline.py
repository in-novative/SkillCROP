#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
TF-IDF baseline for skill retrieval.

Standard sparse TF-IDF (sklearn TfidfVectorizer, L2-normalized, cosine
retrieval) over the same skill_texts.json used by the dense encoder.
Tokenizer matches bm25_baseline.py (lowercase alphanumeric regex) so the
only difference from BM25 is the weighting scheme.

TF-IDF has no fitting on queries, so no leakage concern. Evaluation uses
the shared test-query subset (directly comparable with calibration).

Usage:
  python baselines/tfidf_baseline.py
  python baselines/tfidf_baseline.py --eval-all
"""

import argparse
import json
import os
import time

import numpy as np
import scipy.sparse as sp
from sklearn.feature_extraction.text import TfidfVectorizer

from bm25_baseline import TOKEN_RE  # identical tokenizer as BM25
from common import (add_protocol_args, evaluate_on_test, evaluate_retrieval,
                    prepare_protocol, print_results_table)


def main():
    parser = argparse.ArgumentParser(
        description="TF-IDF baseline (shared test-subset protocol)",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    add_protocol_args(parser)
    parser.add_argument("--sublinear-tf", action="store_true",
                        help="Use log-scaled term frequency (1 + log tf)")
    parser.add_argument("--eval-all", action="store_true",
                        help="Additionally evaluate on the FULL query set")
    parser.add_argument("--output", default=None,
                        help="Output JSON path (default: results/TFIDF_*.json)")
    args = parser.parse_args()

    print("=" * 78)
    print("TF-IDF baseline")
    print("=" * 78)

    # ---- shared protocol (defines the test subset) ----
    protocol = prepare_protocol(args.emb_dir, args.n_clusters,
                                args.train_ratio, args.seed,
                        split_file=getattr(args, "split_file", None))

    # ---- load skill texts ----
    texts_path = os.path.join(args.emb_dir, "skill_texts.json")
    print(f"\nLoading skill texts from {texts_path} ...")
    t0 = time.time()
    with open(texts_path, "r", encoding="utf-8") as f:
        skill_texts = json.load(f)
    print(f"  loaded {len(skill_texts)} texts in {time.time()-t0:.1f}s")

    # ---- fit TF-IDF on skills ----
    print("\n--- Building TF-IDF index ---")
    t0 = time.time()
    vectorizer = TfidfVectorizer(
        tokenizer=lambda s: TOKEN_RE.findall(s.lower()),
        token_pattern=None,      # suppress warning when tokenizer is given
        lowercase=False,         # tokenization already lowercases
        sublinear_tf=args.sublinear_tf,
        norm="l2", use_idf=True, smooth_idf=True,
        dtype=np.float32,
    )
    W = vectorizer.fit_transform(skill_texts)     # [N_skills, V], rows L2-norm
    del skill_texts
    print(f"  TF-IDF matrix {W.shape}, nnz={W.nnz} | "
          f"built in {time.time()-t0:.1f}s")

    # ---- score all queries once ----
    print("\n--- Scoring queries ---")
    queries_all = [m["question"] for m in protocol["query_meta"]]
    Q = vectorizer.transform(queries_all)         # rows L2-norm
    t0 = time.time()
    n_q, k = Q.shape[0], min(args.top_k, W.shape[0])
    rankings_all = np.empty((n_q, k), dtype=np.int64)
    batch = 256
    for start in range(0, n_q, batch):
        end = min(start + batch, n_q)
        S = (Q[start:end] @ W.T).toarray()        # cosine, both sides L2-norm
        ke = min(k, S.shape[1])
        part = np.argpartition(-S, ke - 1, axis=1)[:, :ke]
        row = np.arange(end - start)[:, None]
        order = np.argsort(-S[row, part], axis=1)
        rankings_all[start:end, :ke] = part[row, order]
    print(f"  scored {n_q} queries in {time.time()-t0:.1f}s")

    config = {
        "method": "TF-IDF",
        "sublinear_tf": args.sublinear_tf,
        "emb_dir": args.emb_dir,
        "n_clusters": args.n_clusters,
        "train_ratio": args.train_ratio,
        "seed": args.seed,
        "top_k": args.top_k,
        "n_skills": int(W.shape[0]),
        "n_queries": n_q,
        "vocab_size": int(W.shape[1]),
        "eval_queries": "shared_test_subset",
    }

    # ---- evaluate on shared test subset ----
    test_idx = protocol["test_idx"]
    out = args.output or (f"results/TFIDF_{'sublinear' if args.sublinear_tf else 'plain'}.json")
    print(f"\n--- Evaluation (shared test subset: {len(test_idx)} queries) ---")
    evaluate_on_test(rankings_all[test_idx], protocol,
                     title=f"TF-IDF (sublinear_tf={args.sublinear_tf}) [test subset]",
                     config=config, out_path=out)

    # ---- optional: full query set ----
    if args.eval_all:
        print(f"\n--- Evaluation (ALL {n_q} queries) ---")
        results = evaluate_retrieval(rankings_all,
                                     protocol["gold_index_sets"],
                                     protocol["ds_labels"])
        print_results_table(results, title="TF-IDF [all queries]")

    print("\nDone.")


if __name__ == "__main__":
    main()
