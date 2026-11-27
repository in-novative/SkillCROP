#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
BM25 baseline for skill retrieval.

Sparse lexical scoring over the same skill_texts.json used by the dense
encoder (name + description + content), so text content matches the dense
pipeline exactly.

Implementation: vectorized sparse-matrix BM25 (Lucene-style IDF)
  score(q, d) = Σ_{t∈q} tf_q(t) · idf(t) · tf_dt·(k1+1) / (tf_dt + k1·(1−b+b·|d|/avgdl))
  idf(t)      = ln(1 + (N − df + 0.5) / (df + 0.5))

BM25 has no fitting step, so there is no leakage concern. Evaluation still
uses the shared test-query subset by default (directly comparable with
calibration results); --eval-all additionally reports full-set metrics.

Usage:
  python baselines/bm25_baseline.py
  python baselines/bm25_baseline.py --k1 1.2 --eval-all
"""

import argparse
import json
import os
import re
import time
from array import array
from collections import Counter

import numpy as np
import scipy.sparse as sp

from common import (add_protocol_args, evaluate_on_test, evaluate_retrieval,
                    prepare_protocol, print_results_table)

TOKEN_RE = re.compile(r"[a-z0-9]+")


def tokenize(text):
    """Lowercase word tokenization."""
    return TOKEN_RE.findall(text.lower())


def build_bm25_matrix(texts, k1=1.5, b=0.75, verbose=True):
    """Build CSR doc-term matrix W [n_docs, n_vocab] with BM25 weights.

    W[d, t] = idf(t) * tf_dt*(k1+1) / (tf_dt + k1*(1 - b + b*dl_d/avgdl))

    Two passes over texts; only per-doc Counters are kept transiently.
    """
    t0 = time.time()
    N = len(texts)

    # --- Pass 1: tokenize once -> per-doc tf, doc lengths, doc frequencies ---
    tf_counters = []
    doc_lens = np.empty(N, dtype=np.float64)
    df = Counter()
    for d, text in enumerate(texts):
        cnt = Counter(tokenize(text))
        tf_counters.append(cnt)
        doc_lens[d] = sum(cnt.values())
        df.update(cnt.keys())

    vocab = {t: j for j, t in enumerate(sorted(df))}
    V = len(vocab)
    if verbose:
        print(f"  vocab size: {V}")

    # Lucene-style smoothed IDF (always positive)
    idf = np.empty(V, dtype=np.float64)
    for t, j in vocab.items():
        idf[j] = np.log(1.0 + (N - df[t] + 0.5) / (df[t] + 0.5))

    # --- Pass 2: tf counters -> BM25 weights ---
    avgdl = doc_lens.mean()
    norm = k1 * (1.0 - b + b * doc_lens / avgdl)  # [N] per-doc normalizer

    rows = array("i")
    cols = array("i")
    vals = array("f")
    for d, cnt in enumerate(tf_counters):
        nd = norm[d]
        for t, f in cnt.items():
            rows.append(d)
            cols.append(vocab[t])
            vals.append(idf[vocab[t]] * f * (k1 + 1.0) / (f + nd))
    del tf_counters

    W = sp.csr_matrix(
        (np.frombuffer(vals, dtype=np.float32),
         (np.frombuffer(rows, dtype=np.int32),
          np.frombuffer(cols, dtype=np.int32))),
        shape=(N, V), dtype=np.float32)
    if verbose:
        print(f"  BM25 matrix {W.shape}, nnz={W.nnz}, "
              f"avgdl={avgdl:.1f} | built in {time.time()-t0:.1f}s")
    return W, vocab


def build_query_matrix(queries, vocab):
    """CSR query-term-count matrix Q [n_queries, n_vocab]."""
    rows, cols, vals = [], [], []
    for i, q in enumerate(queries):
        cnt = Counter(t for t in tokenize(q) if t in vocab)
        for t, f in cnt.items():
            rows.append(i)
            cols.append(vocab[t])
            vals.append(float(f))
    return sp.csr_matrix((vals, (rows, cols)), shape=(len(queries), len(vocab)),
                         dtype=np.float32)


def bm25_topk(W, Q, top_k, batch_size=256):
    """Score all queries against all docs; return top-k doc indices [Q, k]."""
    n_q = Q.shape[0]
    n_docs = W.shape[0]
    k = min(top_k, n_docs)
    rankings = np.empty((n_q, k), dtype=np.int64)
    for start in range(0, n_q, batch_size):
        end = min(start + batch_size, n_q)
        S = (Q[start:end] @ W.T).toarray()      # [b, n_docs]
        k_eff = min(k, S.shape[1])
        part = np.argpartition(-S, k_eff - 1, axis=1)[:, :k_eff]
        row = np.arange(end - start)[:, None]
        order = np.argsort(-S[row, part], axis=1)
        rankings[start:end, :k_eff] = part[row, order]
    return rankings


def main():
    parser = argparse.ArgumentParser(
        description="BM25 baseline (shared test-subset protocol)",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    add_protocol_args(parser)
    parser.add_argument("--k1", type=float, default=1.5)
    parser.add_argument("--b", type=float, default=0.75)
    parser.add_argument("--eval-all", action="store_true",
                        help="Additionally evaluate on the FULL query set")
    parser.add_argument("--output", default=None,
                        help="Output JSON path (default: results/BM25_*.json)")
    args = parser.parse_args()

    print("=" * 78)
    print(f"BM25 baseline  (k1={args.k1}, b={args.b})")
    print("=" * 78)

    # ---- shared protocol (defines the test subset) ----
    protocol = prepare_protocol(args.emb_dir, args.n_clusters,
                                args.train_ratio, args.seed,
                        split_file=getattr(args, "split_file", None))

    # ---- load skill texts (same texts the dense encoder saw) ----
    texts_path = os.path.join(args.emb_dir, "skill_texts.json")
    print(f"\nLoading skill texts from {texts_path} ...")
    t0 = time.time()
    with open(texts_path, "r", encoding="utf-8") as f:
        skill_texts = json.load(f)
    print(f"  loaded {len(skill_texts)} texts in {time.time()-t0:.1f}s")

    # ---- build BM25 index ----
    print("\n--- Building BM25 index ---")
    W, vocab = build_bm25_matrix(skill_texts, k1=args.k1, b=args.b)
    del skill_texts

    # ---- score all queries once, reuse for test subset / full set ----
    print("\n--- Scoring queries ---")
    queries_all = [m["question"] for m in protocol["query_meta"]]
    Q = build_query_matrix(queries_all, vocab)
    t0 = time.time()
    rankings_all = bm25_topk(W, Q, args.top_k)
    print(f"  scored {len(queries_all)} queries in {time.time()-t0:.1f}s")

    config = {
        "method": "BM25",
        "k1": args.k1,
        "b": args.b,
        "emb_dir": args.emb_dir,
        "n_clusters": args.n_clusters,
        "train_ratio": args.train_ratio,
        "seed": args.seed,
        "top_k": args.top_k,
        "n_skills": int(W.shape[0]),
        "n_queries": len(queries_all),
        "vocab_size": len(vocab),
        "eval_queries": "shared_test_subset",
    }

    # ---- evaluate on shared test subset ----
    test_idx = protocol["test_idx"]
    out = args.output or f"results/BM25_k1{args.k1}_b{args.b}.json"
    print(f"\n--- Evaluation (shared test subset: {len(test_idx)} queries) ---")
    evaluate_on_test(rankings_all[test_idx], protocol,
                     title=f"BM25 (k1={args.k1}, b={args.b}) [test subset]",
                     config=config, out_path=out)

    # ---- optional: full query set (leakage-free for BM25) ----
    if args.eval_all:
        print(f"\n--- Evaluation (ALL {len(queries_all)} queries) ---")
        results = evaluate_retrieval(rankings_all,
                                     protocol["gold_index_sets"],
                                     protocol["ds_labels"])
        print_results_table(
            results, title=f"BM25 (k1={args.k1}, b={args.b}) [all queries]")

    print("\nDone.")


if __name__ == "__main__":
    main()
