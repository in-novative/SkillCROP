#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
BGE dense retrieval baselines (encoder-generalization check).

  --encoder base : BAAI/bge-base-en-v1.5 (Xiao et al., "C-Pack", SIGIR
                   2024, arXiv:2309.07597) — 768-d, skills truncated at
                   512 tokens, queries prefixed with the retrieval
                   instruction.
  --encoder m3   : BAAI/bge-m3 (Chen et al., "M3-Embedding", Findings of
                   ACL 2024, arXiv:2402.03216) — 1024-d dense, 8192-token
                   skills (same budget as the reference Qwen3 export).

Raw dense cosine retrieval with a DIFFERENT encoder family, evaluated on
EXACTLY the same shared test-query subset as every other baseline: the
train/test split is defined by the reference embeddings (--emb-dir,
default embeddings_sra) — centering + K-Means there fixes the 2700 test
queries — while the retrieval vectors come from the BGE export dir
(baselines/bge_export_embeddings.py). Row alignment (skill ids, query
order) is verified against the reference export before retrieval.

Usage:
  python baselines/bge_dense_baseline.py --encoder base
  python baselines/bge_dense_baseline.py --encoder m3
"""

import argparse
import json
import os
import time

import numpy as np

from common import (add_protocol_args, evaluate_on_test, prepare_protocol,
                    retrieve_topk)

ENCODER_DIRS = {
    "base": "embeddings_bge",
    "m3": "embeddings_bge_m3",
}
ENCODER_LABELS = {
    "base": "BGE-base-en-v1.5",
    "m3": "BGE-M3",
}


def load_bge_embeddings(bge_dir):
    """Load a BGE export dir (same schema as embeddings_sra)."""
    skill_emb = np.load(os.path.join(bge_dir, "skill_embeddings.npy"))
    query_emb = np.load(os.path.join(bge_dir, "query_embeddings.npy"))
    with open(os.path.join(bge_dir, "skill_ids.json"), "r",
              encoding="utf-8") as f:
        skill_ids = json.load(f)
    with open(os.path.join(bge_dir, "query_meta.json"), "r",
              encoding="utf-8") as f:
        query_meta = json.load(f)
    return skill_emb, query_emb, skill_ids, query_meta


def check_alignment(protocol, bge_skill_ids, bge_query_meta):
    """Verify row alignment with the reference export (hard fail if not)."""
    ref_ids = protocol["skill_ids"]
    if list(bge_skill_ids) != list(ref_ids):
        n_mis = sum(a != b for a, b in zip(bge_skill_ids, ref_ids))
        raise ValueError(
            f"skill row order mismatch vs reference ({n_mis} positions); "
            f"re-export the BGE embeddings from the same corpus")
    ref_q = [m["question"] for m in protocol["query_meta"]]
    bge_q = [m["question"] for m in bge_query_meta]
    if len(bge_q) != len(ref_q):
        raise ValueError(f"query count mismatch: bge={len(bge_q)} "
                         f"ref={len(ref_q)}")
    n_mis = sum(a != b for a, b in zip(bge_q, ref_q))
    if n_mis:
        raise ValueError(f"query row order mismatch vs reference "
                         f"({n_mis} positions)")
    print(f"  [OK] row alignment verified: "
          f"{len(ref_ids)} skills, {len(ref_q)} queries")


def main():
    parser = argparse.ArgumentParser(
        description="BGE dense baseline (shared test-subset protocol)",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    parser.add_argument("--encoder", choices=list(ENCODER_DIRS.keys()),
                        default="base", help="Which BGE export to evaluate")
    parser.add_argument("--bge-dir", default=None,
                        help="BGE embedding dir "
                             f"(default: {ENCODER_DIRS['base']} / "
                             f"{ENCODER_DIRS['m3']})")
    add_protocol_args(parser)  # --emb-dir = REFERENCE embeddings (split)
    parser.add_argument("--output", default=None,
                        help="Output JSON path "
                             "(default: results/BGE_{encoder}_dense.json)")
    args = parser.parse_args()

    bge_dir = args.bge_dir or ENCODER_DIRS[args.encoder]
    label = ENCODER_LABELS[args.encoder]

    print("=" * 78)
    print(f"BGE dense baseline  ({label})")
    print(f"  retrieval vectors: {bge_dir}")
    print(f"  split protocol:    {args.emb_dir} (reference)")
    print("=" * 78)

    # ---- shared protocol (test subset defined by the reference encoder) ----
    protocol = prepare_protocol(args.emb_dir, args.n_clusters,
                                args.train_ratio, args.seed,
                        split_file=getattr(args, "split_file", None))
    test_idx = protocol["test_idx"]

    # ---- load BGE embeddings + verify alignment ----
    print(f"\n--- Loading BGE embeddings from {bge_dir} ---")
    t0 = time.time()
    skill_emb, query_emb, bge_ids, bge_meta = load_bge_embeddings(bge_dir)
    print(f"  loaded in {time.time()-t0:.1f}s | "
          f"skills={skill_emb.shape} queries={query_emb.shape}")
    check_alignment(protocol, bge_ids, bge_meta)

    # ---- raw dense retrieval ----
    print(f"\n--- Dense retrieval (top-{args.top_k}) ---")
    t0 = time.time()
    rankings = retrieve_topk(query_emb[test_idx], skill_emb, args.top_k)
    print(f"  done in {time.time()-t0:.1f}s")

    # ---- evaluate ----
    config = {
        "method": f"BGE dense ({label})",
        "encoder": label,
        "bge_dir": bge_dir,
        "reference_emb_dir": args.emb_dir,
        "n_clusters": args.n_clusters,
        "train_ratio": args.train_ratio,
        "seed": args.seed,
        "top_k": args.top_k,
        "embedding_dim": int(skill_emb.shape[1]),
        "n_queries_eval": int(len(test_idx)),
        "eval_queries": "shared_test_subset",
    }
    out = args.output or f"results/BGE_{args.encoder}_dense.json"
    print(f"\n--- Evaluation (shared test subset: {len(test_idx)} queries) ---")
    evaluate_on_test(rankings, protocol,
                     title=f"{label} dense [test subset]",
                     config=config, out_path=out)

    print("\nDone.")


if __name__ == "__main__":
    main()
