#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Canonical two-stage reranking for SRA-Bench (GPU required).

Category: two_stage (downstream enhancement, NOT comparable 1:1 with
single-stage methods — stage 1 provides the candidate pool).

Protocol: reads the canonical split manifest (splits/sra_canonical.json)
and the locked SkillDOC config from results/canonical_sra.json. Test
queries are reranked ONCE with fixed hyperparameters (depth=50, max_len
=1024) — no dev sweep (the reranker itself is used as-is).

Stage-1 variants reranked:
  - Raw          : raw dense top-50
  - SkillDOC     : calibrated dense top-50 (locked K/rank from dev)

Output: results/canonical_sra_rerank.json (canonical metadata format).

Usage (your GPU terminal):
  python -m experiments.canonical_sra_rerank [--device cuda]
"""

import argparse
import hashlib
import json
import os
import sys
import time

import numpy as np

from calibration_pipeline import (
    build_gold_sets, evaluate_retrieval, fit_query_clusters,
    l2_normalize_rows, load_embeddings, retrieve_topk,
)

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                                "baselines"))
from dense_rerank_baseline import rerank_pairs  # noqa: E402

EMB_DIR = "embeddings_sra"
SPLIT_PATH = "splits/sra_canonical.json"
CANON_PATH = "results/canonical_sra.json"
OUTPUT_PATH = "results/canonical_sra_rerank.json"
RERANK_DEPTH = 50
MAX_LENGTH = 1024


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model-path",
                        default="models/Qwen3-Reranker-0.6B")
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--device", default=None)
    parser.add_argument("--top-k", type=int, default=1000)
    args = parser.parse_args()

    import torch
    device = args.device or ("cuda" if torch.cuda.is_available() else "cpu")
    print(f"device: {device}")

    skill_emb, query_emb, skill_ids, query_meta = load_embeddings(EMB_DIR)
    gold_sets, ds_labels = build_gold_sets(query_meta, skill_ids)
    with open(SPLIT_PATH) as f:
        manifest = json.load(f)
    with open(CANON_PATH) as f:
        canon = json.load(f)

    test_idx = np.array(manifest["test_indices"])
    test_qids = [manifest["query_ids"][i] for i in test_idx]
    test_gold = [gold_sets[i] for i in test_idx]
    test_ds = [ds_labels[i] for i in test_idx]
    train_idx = np.array(manifest["train_indices"])

    # locked SkillDOC config
    cfg = canon["test_results"]["SkillDOC"]["config"]
    K, rank = cfg["K"], cfg["proj_rank"]
    print(f"locked SkillDOC: K={K}, rank={rank}")

    # centered space + SkillDOC basis (refit deterministically)
    mu_s = skill_emb.mean(axis=0).astype(np.float64)
    skill_c = (skill_emb - mu_s).astype(np.float64)
    query_c = (query_emb - mu_s).astype(np.float64)
    import io, contextlib
    with contextlib.redirect_stdout(io.StringIO()):
        labels, _ = fit_query_clusters(query_c, train_idx, K,
                                        manifest["seed"])
    s_norm = l2_normalize_rows(skill_c.astype(np.float32))
    all_V = []
    for c in range(K):
        members = train_idx[labels[train_idx] == c]
        if len(members) < rank + 2:
            continue
        q_tr = query_c[members]
        qn = l2_normalize_rows(q_tr.astype(np.float32))
        top1 = np.argmax(qn @ s_norm.T, axis=1)
        resid = q_tr - skill_c[top1]
        _, _, Vt = np.linalg.svd(resid, full_matrices=False)
        all_V.append(Vt[:rank].T)
    V_all = np.hstack(all_V)
    U, sv, _ = np.linalg.svd(V_all, full_matrices=False)
    keep = sv > max(np.finfo(np.float32).eps * max(V_all.shape) * sv[0],
                    1e-7)
    V = U[:, keep]

    def proj(X):
        return X - (X @ V) @ V.T

    skill_doc = proj(skill_c)

    # stage-1 rankings
    dense_raw = retrieve_topk(query_emb[test_idx], skill_emb, args.top_k)
    dense_doc = retrieve_topk(proj(query_c[test_idx]), skill_doc,
                              args.top_k)

    # texts
    skill_texts = json.load(open(os.path.join(EMB_DIR, "skill_texts.json")))
    q_texts = [query_meta[i]["question"] for i in test_idx]

    # reranker
    from transformers import AutoModelForCausalLM, AutoTokenizer
    print(f"loading reranker from {args.model_path} ...")
    tokenizer = AutoTokenizer.from_pretrained(args.model_path)
    model = AutoModelForCausalLM.from_pretrained(
        args.model_path,
        torch_dtype=torch.float16 if device.startswith("cuda")
        else torch.float32).to(device)
    model.eval()

    hashes = {}
    for name in ["skill_embeddings", "query_embeddings"]:
        h = hashlib.sha256()
        with open(os.path.join(EMB_DIR, name + ".npy"), "rb") as f:
            for chunk in iter(lambda: f.read(1 << 22), b""):
                h.update(chunk)
        hashes[name] = h.hexdigest()

    n_q, d = len(test_idx), RERANK_DEPTH
    results = {}
    for stage1_name, dense in [("Raw", dense_raw),
                                ("SkillDOC", dense_doc)]:
        q_flat, c_flat = [], []
        for qi in range(n_q):
            for si in dense[qi, :d]:
                q_flat.append(q_texts[qi])
                c_flat.append(skill_texts[si])
        print(f"  [{stage1_name}] scoring {len(q_flat)} pairs ...")
        t0 = time.time()
        sc = rerank_pairs(model, tokenizer, q_flat, c_flat,
                          MAX_LENGTH, args.batch_size, device)
        print(f"  [{stage1_name}] rerank done in {time.time()-t0:.1f}s")
        rankings = dense.copy()
        sc = sc.reshape(n_q, d)
        for qi in range(n_q):
            order = np.argsort(-sc[qi])
            rankings[qi, :d] = dense[qi, :d][order]
        full, det = evaluate_retrieval(rankings, test_gold, test_ds,
                                       query_ids=test_qids,
                                       return_details=True,
                                       include_macro_dataset=True)
        results[f"{stage1_name} + rerank"] = {
            "category": "two_stage",
            "config": {"stage1": stage1_name,
                       "reranker": "Qwen3-Reranker-0.6B",
                       "rerank_depth": d, "max_length": MAX_LENGTH,
                       "model_path": args.model_path},
            "metrics": full["OVERALL"],
            "macro_domain": full["MACRO_DATASET"],
            "per_domain": {ds: full[ds] for ds in full
                           if ds not in ("OVERALL", "MACRO_DATASET")},
            "stats": det["stats"],
            "per_query": det["per_query"],
        }
        m = full["OVERALL"]
        print(f"  [TEST] {stage1_name} + rerank   "
              f"R@10={m['R@10']*100:6.2f} MAP={m['MAP']*100:6.2f} "
              f"MRR={m['MRR@10']*100:6.2f} R@1={m['R@1']*100:6.2f} "
              f"R@20={m['R@20']*100:6.2f}")

    output = {
        "canonical_protocol": {
            "dataset": "SRA-Bench",
            "split_manifest": os.path.abspath(SPLIT_PATH),
            "selection_rule": "no sweep: fixed depth/max_len; "
                              "stage-1 SkillDOC config locked from dev",
            "model_version": canon["canonical_protocol"]["model_version"],
            "embedding_hashes": hashes,
        },
        "test_query_ids": test_qids,
        "test_results": results,
    }
    with open(OUTPUT_PATH, "w") as f:
        json.dump(output, f)
    print(f"\nSaved to {OUTPUT_PATH} "
          f"({os.path.getsize(OUTPUT_PATH)/1e6:.1f} MB)")


if __name__ == "__main__":
    main()
