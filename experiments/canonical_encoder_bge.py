#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
E12 (canonical): encoder generalization with BGE-base-en-v1.5.

Re-runs Raw / Centering / SkillDOC under the canonical protocol using the
BGE embeddings (row-aligned with the Qwen3 embeddings: identical query
order, question text, gold annotations, and skill order — verified at
load time). SkillDOC's (K, R) is re-selected on the canonical DEV split
with the BGE embeddings (the Qwen3 projection must NOT be transferred);
fitting uses TRAIN queries only; TEST is evaluated once.

Dev grid (fixed a priori): K in {1,2,4,6,8,13,20} x R in {1,2,3,5},
selection rule: dev R@10, MAP tie-break — same as the main experiments.

Usage:
  python -m experiments.canonical_encoder_bge --dataset sra
  python -m experiments.canonical_encoder_bge --dataset skillret
"""

import argparse
import contextlib
import hashlib
import io
import json
import os
import time

import numpy as np

from calibration_pipeline import (
    build_gold_sets, evaluate_retrieval, fit_query_clusters,
    l2_normalize_rows, load_embeddings, retrieve_topk,
)

DATASETS = {
    "sra": {"bge_dir": "embeddings_bge",
            "ref_dir": "embeddings_sra",
            "split": "splits/sra_canonical.json",
            "label": "SRA-Bench"},
    "skillret": {"bge_dir": "embeddings_skillret_bge_base",
                 "ref_dir": "embeddings_skillret",
                 "split": "splits/skillret_canonical.json",
                 "label": "SkillRet"},
}
SEED = 42
TOP_K = 1000
K_GRID = (1, 2, 4, 6, 8, 13, 20)
R_GRID = (1, 2, 3, 5)
METRICS = ("MAP", "MRR@10", "R@1", "R@10", "R@50", "nDCG@10")


def verify_alignment(bge_dir, ref_dir):
    """BGE rows must match the reference (Qwen3) rows exactly."""
    b_meta = json.load(open(os.path.join(bge_dir, "query_meta.json")))
    r_meta = json.load(open(os.path.join(ref_dir, "query_meta.json")))
    assert len(b_meta) == len(r_meta), "query count mismatch"
    for a, b in zip(r_meta, b_meta):
        assert str(a["question"]) == str(b["question"]), "question mismatch"
        assert a["dataset"] == b["dataset"], "dataset mismatch"
        assert a.get("skill_annotations") == b.get("skill_annotations"), \
            "gold annotation mismatch"
    b_skills = json.load(open(os.path.join(bge_dir, "skill_ids.json")))
    r_skills = json.load(open(os.path.join(ref_dir, "skill_ids.json")))
    assert b_skills == r_skills, "skill id order mismatch"
    se = np.load(os.path.join(bge_dir, "skill_embeddings.npy"), mmap_mode="r")
    qe = np.load(os.path.join(bge_dir, "query_embeddings.npy"), mmap_mode="r")
    sn = np.linalg.norm(np.asarray(se[:200]), axis=1)
    qn = np.linalg.norm(np.asarray(qe[:200]), axis=1)
    assert abs(sn.mean() - 1) < 1e-3 and abs(qn.mean() - 1) < 1e-3, \
        "BGE embeddings are not L2-normalized"


def emb_hash(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 22), b""):
            h.update(chunk)
    return h.hexdigest()


def fit_skilldoc(skill_c, query_c, train_idx, K, rank, seed):
    with contextlib.redirect_stdout(io.StringIO()):
        labels, _ = fit_query_clusters(query_c, train_idx, K, seed)
    s_norm = l2_normalize_rows(skill_c.astype(np.float32))
    Vcs = []
    for c in range(K):
        members = train_idx[labels[train_idx] == c]
        if len(members) < rank + 2:
            continue
        q_tr = query_c[members]
        qn = l2_normalize_rows(q_tr.astype(np.float32))
        top1 = np.argmax(qn @ s_norm.T, axis=1)
        resid = q_tr - skill_c[top1]
        _, _, Vt = np.linalg.svd(resid, full_matrices=False)
        Vcs.append(Vt[:rank].T)
    if not Vcs:
        return None
    V_all = np.hstack(Vcs)
    U, sv, _ = np.linalg.svd(V_all, full_matrices=False)
    keep = sv > max(np.finfo(np.float32).eps * max(V_all.shape) * sv[0],
                    1e-7)
    return U[:, keep]


def evaluate(V, skill_c, query_c, idx, gold, ds, qids):
    if V is None:
        return None
    rk = retrieve_topk(query_c[idx] - (query_c[idx] @ V) @ V.T,
                       skill_c - (skill_c @ V) @ V.T, TOP_K)
    full = evaluate_retrieval(rk, gold, ds, query_ids=qids,
                              include_macro_dataset=True)
    return full


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", choices=sorted(DATASETS), default="sra")
    args = parser.parse_args()
    spec = DATASETS[args.dataset]
    t0 = time.time()

    print(f"[{spec['label']}] verifying BGE/reference row alignment ...")
    verify_alignment(spec["bge_dir"], spec["ref_dir"])
    print("  alignment OK (questions, gold, skill order, L2 norms)")

    skill_emb, query_emb, skill_ids, query_meta = \
        load_embeddings(spec["bge_dir"])
    gold_sets, ds_labels = build_gold_sets(query_meta, skill_ids)
    with open(spec["split"]) as f:
        manifest = json.load(f)
    train_idx = np.array(manifest["train_indices"])
    dev_idx = np.array(manifest["dev_indices"])
    test_idx = np.array(manifest["test_indices"])
    dev_gold = [gold_sets[i] for i in dev_idx]
    dev_ds = [ds_labels[i] for i in dev_idx]
    dev_qids = [manifest["query_ids"][i] for i in dev_idx]
    test_gold = [gold_sets[i] for i in test_idx]
    test_ds = [ds_labels[i] for i in test_idx]
    test_qids = [manifest["query_ids"][i] for i in test_idx]

    mu_s = skill_emb.mean(axis=0).astype(np.float64)
    skill_c = (skill_emb - mu_s).astype(np.float64)
    query_c = (query_emb - mu_s).astype(np.float64)

    # ---- dev sweep for SkillDOC (K, R) on BGE ----
    dev_rows = []
    best = None
    for K in K_GRID:
        for R in R_GRID:
            V = fit_skilldoc(skill_c, query_c, train_idx, K, R, SEED)
            full = evaluate(V, skill_c, query_c, dev_idx, dev_gold,
                            dev_ds, dev_qids)
            if full is None:
                continue
            m = full["OVERALL"]
            dev_rows.append({"K": K, "rank": R,
                             "R@10": m["R@10"], "MAP": m["MAP"]})
            if best is None or (m["R@10"], m["MAP"]) > \
                    (best[2], best[3]):
                best = (K, R, m["R@10"], m["MAP"])
            print(f"  dev K={K:<3} R={R}  R@10={m['R@10']*100:6.2f} "
                  f"MAP={m['MAP']*100:6.2f}")
    K, R = best[0], best[1]
    print(f"  dev-best: K={K}, R={R} (R@10 rule, MAP tie-break)")

    # ---- one-shot test evaluation ----
    test_results = {}

    rk = retrieve_topk(query_emb[test_idx], skill_emb, TOP_K)
    full = evaluate_retrieval(rk, test_gold, test_ds, query_ids=test_qids,
                              include_macro_dataset=True)
    test_results["Raw"] = {
        "category": "offline_inductive",
        "config": {"encoder": "bge-base-en-v1.5", "dim": int(skill_emb.shape[1])},
        "metrics": {k: full["OVERALL"][k] for k in METRICS},
        "macro_R@10": full["MACRO_DATASET"]["R@10"],
        "per_domain_R@10": {d: full[d]["R@10"] for d in full
                            if d not in ("OVERALL", "MACRO_DATASET")},
    }

    rk = retrieve_topk(query_c[test_idx], skill_c, TOP_K)
    full = evaluate_retrieval(rk, test_gold, test_ds, query_ids=test_qids,
                              include_macro_dataset=True)
    test_results["Centering"] = {
        "category": "offline_inductive",
        "config": {"encoder": "bge-base-en-v1.5",
                   "dim": int(skill_emb.shape[1])},
        "metrics": {k: full["OVERALL"][k] for k in METRICS},
        "macro_R@10": full["MACRO_DATASET"]["R@10"],
        "per_domain_R@10": {d: full[d]["R@10"] for d in full
                            if d not in ("OVERALL", "MACRO_DATASET")},
    }

    V = fit_skilldoc(skill_c, query_c, train_idx, K, R, SEED)
    full = evaluate(V, skill_c, query_c, test_idx, test_gold, test_ds,
                    test_qids)
    test_results["SkillDOC"] = {
        "category": "offline_inductive",
        "config": {"encoder": "bge-base-en-v1.5",
                   "dim": int(skill_emb.shape[1]),
                   "K": K, "proj_rank": R, "seed": SEED},
        "metrics": {k: full["OVERALL"][k] for k in METRICS},
        "macro_R@10": full["MACRO_DATASET"]["R@10"],
        "per_domain_R@10": {d: full[d]["R@10"] for d in full
                            if d not in ("OVERALL", "MACRO_DATASET")},
    }

    for name, r in test_results.items():
        m = r["metrics"]
        print(f"  [test] {name:<10} R@1={m['R@1']*100:6.2f} "
              f"R@10={m['R@10']*100:6.2f} MAP={m['MAP']*100:6.2f} "
              f"MRR@10={m['MRR@10']*100:6.2f} "
              f"macro={r['macro_R@10']*100:6.2f}")

    output = {
        "experiment": "E12 encoder generalization: BGE-base-en-v1.5 "
                      "(canonical protocol)",
        "dataset": spec["label"],
        "canonical_protocol": {
            "split_manifest": os.path.abspath(spec["split"]),
            "encoder": "bge-base-en-v1.5",
            "embedding_dim": int(skill_emb.shape[1]),
            "embedding_hashes": {
                "skill": emb_hash(os.path.join(spec["bge_dir"],
                                               "skill_embeddings.npy")),
                "query": emb_hash(os.path.join(spec["bge_dir"],
                                               "query_embeddings.npy")),
            },
            "alignment_verified": "row-aligned with Qwen3 reference "
                                  "(questions, gold, skill order, L2 norms)",
            "selection_rule": "dev R@10 with MAP tie-break over "
                              f"K{list(K_GRID)} x R{list(R_GRID)}",
        },
        "dev_selection": {"SkillDOC": dev_rows,
                          "selected": {"K": K, "rank": R}},
        "test_results": test_results,
    }
    out_path = f"results/encoder_bge_{args.dataset}.json"
    with open(out_path, "w") as f:
        json.dump(output, f, indent=1)
    print(f"\nSaved to {out_path} ({time.time()-t0:.0f}s)")


if __name__ == "__main__":
    main()
