#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
SPLADE baseline (naver/splade-cocondenser-ensembledistil, Luan et al. 2021).

Sparse lexical expansion via BERT MLM logits:
  v = log(1 + relu(logits)),  score(q, d) = q · d   (dot product, standard)

Loaded through sentence-transformers SparseEncoder (checkpoint ships in that
format: MLMTransformer + SpladePooling), so pooling is exact — no manual
reimplementation. Docs are truncated at 512 wordpiece tokens (BERT limit;
skill bodies are longer, reported as-is).

SPLADE is zero-shot here (no fitting on queries) -> no leakage. Evaluated on
the shared test-query subset by default; --eval-all adds full-set metrics.

Runs on CPU (208 cores) in ~20-40 min for the full 26k-skill corpus.

Usage:
  python baselines/splade_baseline.py
  python baselines/splade_baseline.py --eval-all --batch-size 64
"""

import argparse
import os
import time

import numpy as np
import scipy.sparse as sp

from common import (add_protocol_args, evaluate_on_test, evaluate_retrieval,
                    prepare_protocol, print_results_table)

MODEL_PATH = "models/splade-cocondenser-ensembledistil"


def encode_sparse(model, texts, batch_size, desc):
    """Encode texts -> CSR matrix [N, vocab]. Dense chunks converted per batch."""
    chunks = []
    t0 = time.time()
    n = len(texts)
    for start in range(0, n, batch_size):
        batch = texts[start:start + batch_size]
        out = model.encode(batch, batch_size=batch_size,
                           show_progress_bar=False)
        # out: torch Tensor (dense or sparse layout) -> numpy
        if hasattr(out, "is_sparse") and out.is_sparse:
            out = out.to_dense()
        arr = out.detach().cpu().numpy() if hasattr(out, "detach") else out
        chunks.append(sp.csr_matrix(arr))
        if (start // batch_size) % 50 == 0:
            done = start + len(batch)
            rate = done / max(time.time() - t0, 1e-9)
            eta = (n - done) / max(rate, 1e-9)
            print(f"    [{desc}] {done}/{n} ({rate:.1f} docs/s, "
                  f"ETA {eta/60:.0f}m)", flush=True)
    W = sp.vstack(chunks, format="csr")
    print(f"  [{desc}] done in {(time.time()-t0)/60:.1f}m | "
          f"{W.shape}, nnz={W.nnz}, {W.nnz/W.shape[0]:.0f} nnz/doc")
    return W


def sparse_topk(Q, W, top_k, batch=512):
    """Top-k doc indices per query from sparse dot products."""
    n_q = Q.shape[0]
    k = min(top_k, W.shape[0])
    rankings = np.empty((n_q, k), dtype=np.int64)
    for start in range(0, n_q, batch):
        end = min(start + batch, n_q)
        S = (Q[start:end] @ W.T).toarray()       # [b, N] dense
        part = np.argpartition(-S, k - 1, axis=1)[:, :k]
        row = np.arange(end - start)[:, None]
        order = np.argsort(-S[row, part], axis=1)
        rankings[start:end] = part[row, order]
    return rankings


def main():
    parser = argparse.ArgumentParser(
        description="SPLADE baseline (shared test-subset protocol)",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    add_protocol_args(parser)
    parser.add_argument("--model-path", default=MODEL_PATH)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--threads", type=int, default=104,
                        help="torch CPU threads")
    parser.add_argument("--eval-all", action="store_true",
                        help="Additionally evaluate on the FULL query set")
    parser.add_argument("--output", default=None,
                        help="Output JSON path (default: results/SPLADE.json)")
    args = parser.parse_args()

    import torch
    torch.set_num_threads(args.threads)
    from sentence_transformers import SparseEncoder

    print("=" * 78)
    print("SPLADE baseline (cocondenser-ensembledistil)")
    print("=" * 78)

    # ---- shared protocol (defines the test subset) ----
    protocol = prepare_protocol(args.emb_dir, args.n_clusters,
                                args.train_ratio, args.seed,
                        split_file=getattr(args, "split_file", None))
    test_idx = protocol["test_idx"]

    # ---- load skill texts ----
    import json
    texts_path = os.path.join(args.emb_dir, "skill_texts.json")
    print(f"\nLoading skill texts from {texts_path} ...")
    with open(texts_path, "r", encoding="utf-8") as f:
        skill_texts = json.load(f)
    print(f"  loaded {len(skill_texts)} texts")

    # ---- model ----
    if not os.path.isdir(args.model_path):
        raise FileNotFoundError(f"SPLADE model not found: {args.model_path} "
                                f"(override with --model-path)")
    print(f"\nLoading SPLADE from {args.model_path} ...")
    model = SparseEncoder(args.model_path)

    # ---- encode skills (full corpus, truncated at 512 by the encoder) ----
    print(f"\n--- Encoding skills (batch={args.batch_size}, "
          f"threads={args.threads}) ---")
    W = encode_sparse(model, skill_texts, args.batch_size, "skills")
    del skill_texts

    # ---- encode queries (test subset by default; all if --eval-all) ----
    eval_idx = np.arange(len(protocol["query_meta"])) if args.eval_all \
        else test_idx
    queries = [protocol["query_meta"][i]["question"] for i in eval_idx]
    print(f"\n--- Encoding {len(queries)} queries ---")
    Q = encode_sparse(model, queries, max(args.batch_size, 128), "queries")

    # ---- retrieve ----
    print(f"\n--- Retrieval (top-{args.top_k}) ---")
    t0 = time.time()
    rankings_all = sparse_topk(Q, W, args.top_k)
    print(f"  done in {time.time()-t0:.1f}s")

    config = {
        "method": "SPLADE (cocondenser-ensembledistil)",
        "model_path": args.model_path,
        "max_seq_length": int(model._first_module().max_seq_length),
        "batch_size": args.batch_size,
        "emb_dir": args.emb_dir,
        "n_clusters": args.n_clusters,
        "train_ratio": args.train_ratio,
        "seed": args.seed,
        "top_k": args.top_k,
        "n_skills": int(W.shape[0]),
        "n_queries_eval": int(len(eval_idx)),
        "vocab_size": int(W.shape[1]),
        "eval_queries": "shared_test_subset" if not args.eval_all
                        else "all+test_subset",
    }

    # ---- evaluate ----
    if args.eval_all:
        # last len(eval_idx) rows correspond to eval_idx order == global order
        print(f"\n--- Evaluation (ALL {len(eval_idx)} queries) ---")
        results = evaluate_retrieval(rankings_all,
                                     protocol["gold_index_sets"],
                                     protocol["ds_labels"])
        print_results_table(results, title="SPLADE [all queries]")
        # test-subset rows for the protocol result
        test_rows = rankings_all[np.searchsorted(eval_idx, test_idx)]
    else:
        test_rows = rankings_all

    out = args.output or "results/SPLADE.json"
    print(f"\n--- Evaluation (shared test subset: {len(test_idx)} queries) ---")
    evaluate_on_test(test_rows, protocol,
                     title="SPLADE (cocondenser-ensembledistil) [test subset]",
                     config=config, out_path=out)

    print("\nDone.")


if __name__ == "__main__":
    main()
