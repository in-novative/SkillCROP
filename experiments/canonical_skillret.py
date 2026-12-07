#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Canonical protocol experiment for SkillRet.

Same protocol as canonical_sra.py (see that file for the rules):
  fixed stratified train/dev/test split saved with query IDs (the
  dataset's own query_id field), all fitting on TRAIN only, all
  hyperparameters selected on DEV only (dev R@10, tie-break dev MAP),
  TEST run once, shared queries/skills/gold/candidate pool, OVERALL +
  MACRO_DATASET + per-domain reporting, full metadata (embedding hashes,
  model version, dev selection table, per-query results) in the output.

Method categories identical:
  offline_inductive : Raw, Centering, ABTT, Whitening, SkillDOC
  test_time_adaptation : Dense PRF
  supervised_oracle : Procrustes, Ridge, SkillDOC (gold anchors)
Two-stage reranking: canonical_skillret_rerank.py (GPU).

Usage:
  python -m experiments.canonical_skillret [--smoke]
"""

import argparse
import hashlib
import json
import os
import time

import numpy as np

from calibration_pipeline import (
    build_gold_sets, evaluate_retrieval, fit_query_clusters,
    l2_normalize_rows, load_embeddings, retrieve_topk,
)

EMB_DIR = "embeddings_skillret"
SPLIT_PATH = "splits/skillret_canonical.json"
OUTPUT_PATH = "results/canonical_skillret.json"
TRAIN_RATIO, DEV_RATIO = 0.6, 0.2

# SkillRet-informed grids (prior sweeps: best K in 4-20, best rank 3-5)
K_GRID = [4, 6, 8, 13, 16, 20]
RANK_GRID = [2, 3, 5, 8]
NPC_GRID = [1, 2, 3, 5, 10]
PRF_M_GRID = [3, 5, 10]
PRF_BETA_GRID = [0.25, 0.5, 1.0]
RIDGE_LAMBDA_GRID = [0.01, 0.1, 1.0, 10.0]

CATEGORY_LABELS = {
    "Raw": "offline_inductive",
    "Centering": "offline_inductive",
    "ABTT": "offline_inductive",
    "Whitening": "offline_inductive",
    "SkillDOC": "offline_inductive",
    "Dense PRF": "test_time_adaptation",
    "Procrustes": "supervised_oracle",
    "Ridge": "supervised_oracle",
    "SkillDOC (gold anchors)": "supervised_oracle",
}


# ---------------------------------------------------------------- splits ---

def make_split_manifest(query_meta, seed):
    """Stratified train/dev/test split by domain, with real query IDs."""
    rng = np.random.RandomState(seed)
    domains = [str(m["dataset"]) for m in query_meta]
    by_domain = {}
    for i, d in enumerate(domains):
        by_domain.setdefault(d, []).append(i)
    train, dev, test = [], [], []
    for d in sorted(by_domain):
        idx = np.array(by_domain[d])
        rng.shuffle(idx)
        n = len(idx)
        n_train = int(round(TRAIN_RATIO * n))
        n_dev = int(round(DEV_RATIO * n))
        train.extend(idx[:n_train].tolist())
        dev.extend(idx[n_train:n_train + n_dev].tolist())
        test.extend(idx[n_train + n_dev:].tolist())
    qids = [str(m["query_id"]) for m in query_meta]
    return {
        "name": "skillret_canonical",
        "seed": seed,
        "stratify": "dataset",
        "ratios": {"train": TRAIN_RATIO, "dev": DEV_RATIO,
                   "test": round(1 - TRAIN_RATIO - DEV_RATIO, 6)},
        "query_ids": qids,
        "question_md5": [hashlib.md5(
            str(m["question"]).encode("utf-8")).hexdigest()
            for m in query_meta],
        "train_query_ids": [qids[i] for i in sorted(train)],
        "dev_query_ids": [qids[i] for i in sorted(dev)],
        "test_query_ids": [qids[i] for i in sorted(test)],
        "train_indices": sorted(train),
        "dev_indices": sorted(dev),
        "test_indices": sorted(test),
    }


def load_or_create_manifest(query_meta, seed):
    if os.path.exists(SPLIT_PATH):
        with open(SPLIT_PATH) as f:
            m = json.load(f)
        cur = [hashlib.md5(str(x["question"]).encode("utf-8")).hexdigest()
               for x in query_meta]
        if m["question_md5"] != cur:
            raise RuntimeError("split manifest does not match query_meta")
        return m
    m = make_split_manifest(query_meta, seed)
    os.makedirs(os.path.dirname(SPLIT_PATH), exist_ok=True)
    with open(SPLIT_PATH, "w") as f:
        json.dump(m, f)
    return m


# ------------------------------------------------------------- methods ----

def skilldoc_fit(skill_c, query_c, train_idx, K, rank, seed,
                 gold_sets=None):
    """Union rank-K calibration. If gold_sets is given, anchors are gold
    skills (oracle); otherwise cosine pseudo top-1."""
    labels, _ = fit_query_clusters(query_c, train_idx, K, seed)
    s_norm = l2_normalize_rows(skill_c.astype(np.float32))
    all_V = []
    for c in range(K):
        members = train_idx[labels[train_idx] == c]
        if len(members) < rank + 2:
            continue
        q_tr = query_c[members]
        if gold_sets is None:
            qn = l2_normalize_rows(q_tr.astype(np.float32))
            sims = qn @ s_norm.T
            top1 = np.argmax(sims, axis=1)
        else:
            top1 = np.full(len(members), -1, dtype=np.int64)
            for i, qi in enumerate(members):
                golds = gold_sets[qi]
                if not golds:
                    continue
                golds = np.array(sorted(golds))
                sims = l2_normalize_rows(
                    q_tr[i:i + 1].astype(np.float32)) @ s_norm[golds].T
                top1[i] = golds[np.argmax(sims[0])]
            ok = top1 >= 0
            q_tr, top1 = q_tr[ok], top1[ok]
            if len(top1) < rank + 1:
                continue
        resid = q_tr - skill_c[top1]
        if len(resid) < rank + 1:
            continue
        _, _, Vt = np.linalg.svd(resid, full_matrices=False)
        all_V.append(Vt[:rank].T)
    V_all = np.hstack(all_V)
    U, sv, _ = np.linalg.svd(V_all, full_matrices=False)
    keep = sv > max(np.finfo(np.float32).eps * max(V_all.shape) * sv[0],
                    1e-7)
    return U[:, keep]


def apply_proj(X, V):
    return X - (X @ V) @ V.T


# ------------------------------------------------------------------ main ---

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--top-k", type=int, default=1000)
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()

    if args.smoke:
        globals()["K_GRID"] = [6]
        globals()["RANK_GRID"] = [3]
        globals()["NPC_GRID"] = [2]
        globals()["PRF_M_GRID"] = [3]
        globals()["PRF_BETA_GRID"] = [0.5]
        globals()["RIDGE_LAMBDA_GRID"] = [1.0]

    t_start = time.time()
    skill_emb, query_emb, skill_ids, query_meta = load_embeddings(EMB_DIR)
    gold_sets, ds_labels = build_gold_sets(query_meta, skill_ids)

    manifest = load_or_create_manifest(query_meta, args.seed)
    train_idx = np.array(manifest["train_indices"])
    dev_idx = np.array(manifest["dev_indices"])
    test_idx = np.array(manifest["test_indices"])
    query_ids_all = manifest["query_ids"]
    print(f"split: train={len(train_idx)} dev={len(dev_idx)} "
          f"test={len(test_idx)} (stratified, seed={args.seed})")

    with open(os.path.join(EMB_DIR, "export_config.json")) as f:
        export_cfg = json.load(f)
    hashes = {}
    for name in ["skill_embeddings", "query_embeddings"]:
        h = hashlib.sha256()
        with open(os.path.join(EMB_DIR, name + ".npy"), "rb") as f:
            for chunk in iter(lambda: f.read(1 << 22), b""):
                h.update(chunk)
        hashes[name] = h.hexdigest()

    def gold_ds(idx):
        return [gold_sets[i] for i in idx], [ds_labels[i] for i in idx]

    dev_gold, dev_ds = gold_ds(dev_idx)
    test_gold, test_ds = gold_ds(test_idx)
    dev_qids = [query_ids_all[i] for i in dev_idx]
    test_qids = [query_ids_all[i] for i in test_idx]

    def eval_rankings(rankings, gold, ds, qids):
        return evaluate_retrieval(rankings, gold, ds, query_ids=qids,
                                  return_details=True,
                                  include_macro_dataset=True)

    def eval_on(query_mat, skill_mat, gold, ds, qids):
        rk = retrieve_topk(query_mat, skill_mat, args.top_k)
        full, det = eval_rankings(rk, gold, ds, qids)
        return full["OVERALL"], det

    # centered space (shared Step 1)
    mu_s = skill_emb.mean(axis=0).astype(np.float64)
    skill_c = (skill_emb - mu_s).astype(np.float64)
    query_c = (query_emb - mu_s).astype(np.float64)

    fit_pool = np.vstack([skill_c, query_c[train_idx]])
    cov = np.cov(fit_pool.T)
    evals, evecs = np.linalg.eigh(cov)
    order = np.argsort(evals)[::-1]
    evals, evecs = evals[order], evecs[:, order]

    def abtt(X, npc):
        return X - (X @ evecs[:, :npc]) @ evecs[:, :npc].T

    eps = 1e-8
    W_zca = evecs @ np.diag(1.0 / np.sqrt(evals + eps)) @ evecs.T

    def whiten(X):
        return X @ W_zca

    dev_table = {}
    test_results = {}
    per_query = {}

    def dev_score(m):
        return (m["R@10"], m["MAP"])

    def run_locked(name, config, rankings):
        full, det = eval_rankings(rankings, test_gold, test_ds, test_qids)
        m = full["OVERALL"]
        test_results[name] = {
            "category": CATEGORY_LABELS[name],
            "config": config,
            "metrics": m,
            "macro_domain": full["MACRO_DATASET"],
            "per_domain": {ds: full[ds] for ds in full
                           if ds not in ("OVERALL", "MACRO_DATASET")},
            "stats": det["stats"],
        }
        per_query[name] = det["per_query"]
        print(f"  [TEST] {name:<28} R@10={m['R@10']*100:6.2f} "
              f"MAP={m['MAP']*100:6.2f} MRR={m['MRR@10']*100:6.2f} "
              f"R@1={m['R@1']*100:6.2f} R@20={m['R@20']*100:6.2f}")

    # ---------------- Raw ----------------
    rk = retrieve_topk(query_emb[test_idx].astype(np.float64), skill_emb,
                       args.top_k)
    run_locked("Raw", {"space": "raw"}, rk)

    # ---------------- Centering ----------------
    rk = retrieve_topk(query_c[test_idx], skill_c, args.top_k)
    run_locked("Centering", {"space": "skill-mean centered"}, rk)

    # ---------------- ABTT (dev sweep) ----------------
    best = None
    for npc in NPC_GRID:
        m, _ = eval_on(abtt(query_c[dev_idx], npc), abtt(skill_c, npc),
                       dev_gold, dev_ds, dev_qids)
        dev_table.setdefault("ABTT", []).append(
            {"npc": npc, **{k: v for k, v in m.items()
                            if k in ("R@10", "MAP", "MRR@10")}})
        if best is None or dev_score(m) > dev_score(best[1]):
            best = (npc, m)
    npc = best[0]
    rk = retrieve_topk(abtt(query_c[test_idx], npc), abtt(skill_c, npc),
                       args.top_k)
    run_locked("ABTT", {"npc": npc,
                        "fit": "centered skills + train queries"}, rk)

    # ---------------- Whitening ----------------
    m, _ = eval_on(whiten(query_c[dev_idx]), whiten(skill_c),
                   dev_gold, dev_ds, dev_qids)
    dev_table.setdefault("Whitening", []).append(
        {"zca": True, **{k: v for k, v in m.items()
                         if k in ("R@10", "MAP", "MRR@10")}})
    rk = retrieve_topk(whiten(query_c[test_idx]), whiten(skill_c),
                       args.top_k)
    run_locked("Whitening", {"zca": True,
                             "fit": "centered skills + train queries"}, rk)

    # ---------------- SkillDOC (dev sweep) ----------------
    best = None
    for K in K_GRID:
        for rank in RANK_GRID:
            V = skilldoc_fit(skill_c, query_c, train_idx, K, rank,
                             args.seed)
            m, _ = eval_on(apply_proj(query_c[dev_idx], V),
                           apply_proj(skill_c, V), dev_gold, dev_ds,
                           dev_qids)
            dev_table.setdefault("SkillDOC", []).append(
                {"K": K, "rank": rank,
                 **{k: v for k, v in m.items()
                    if k in ("R@10", "MAP", "MRR@10")}})
            if best is None or dev_score(m) > dev_score(best[3]):
                best = (K, rank, V, m)
    K_star, rank_star, V_star, _ = best
    print(f"  SkillDOC locked: K={K_star}, rank={rank_star}")
    rk = retrieve_topk(apply_proj(query_c[test_idx], V_star),
                       apply_proj(skill_c, V_star), args.top_k)
    run_locked("SkillDOC", {"K": K_star, "proj_rank": rank_star,
                            "centering": "skill-mean",
                            "fit": "train queries only"}, rk)

    # ---------------- Dense PRF (test-time adaptation) ----------------
    best = None
    for pm in PRF_M_GRID:
        for beta in PRF_BETA_GRID:
            q_dev = query_c[dev_idx]
            stage1 = retrieve_topk(q_dev, skill_c, pm)
            fb = skill_c[stage1].mean(axis=1)
            q_exp = l2_normalize_rows(q_dev + beta * fb)
            m, _ = eval_on(q_exp, skill_c, dev_gold, dev_ds, dev_qids)
            dev_table.setdefault("Dense PRF", []).append(
                {"m": pm, "beta": beta,
                 **{k: v for k, v in m.items()
                    if k in ("R@10", "MAP", "MRR@10")}})
            if best is None or dev_score(m) > dev_score(best[2]):
                best = (pm, beta, m)
    pm, beta, _ = best
    print(f"  Dense PRF locked: m={pm}, beta={beta}")
    q_te = query_c[test_idx]
    stage1 = retrieve_topk(q_te, skill_c, pm)
    fb = skill_c[stage1].mean(axis=1)
    q_exp = l2_normalize_rows(q_te + beta * fb)
    rk = retrieve_topk(q_exp, skill_c, args.top_k)
    run_locked("Dense PRF",
               {"m": pm, "beta": beta, "space": "skill-mean centered",
                "note": "test-time adaptation (pseudo top-m)"}, rk)

    # ---------------- Procrustes (supervised) ----------------
    pairs_q, pairs_s = [], []
    for qi in train_idx:
        for g in gold_sets[qi]:
            pairs_q.append(query_c[qi])
            pairs_s.append(skill_c[g])
    Pq = np.array(pairs_q)
    Ps = np.array(pairs_s)
    Uw, _, Vtw = np.linalg.svd(Pq.T @ Ps)
    Wp = Uw @ Vtw
    rk = retrieve_topk(query_c[test_idx] @ Wp, skill_c, args.top_k)
    run_locked("Procrustes",
               {"fit": "orthogonal Procrustes on train gold pairs",
                "n_pairs": int(len(pairs_q))}, rk)

    # ---------------- Ridge (supervised, dev sweep) ----------------
    best = None
    D = Pq.shape[1]
    G = Pq.T @ Pq
    B = Pq.T @ Ps
    for lam in RIDGE_LAMBDA_GRID:
        W = np.linalg.solve(G + lam * np.eye(D), B)
        m, _ = eval_on(query_c[dev_idx] @ W, skill_c, dev_gold, dev_ds,
                       dev_qids)
        dev_table.setdefault("Ridge", []).append(
            {"lambda": lam, **{k: v for k, v in m.items()
                               if k in ("R@10", "MAP", "MRR@10")}})
        if best is None or dev_score(m) > dev_score(best[2]):
            best = (lam, W, m)
    lam, W_ridge, _ = best
    print(f"  Ridge locked: lambda={lam}")
    rk = retrieve_topk(query_c[test_idx] @ W_ridge, skill_c, args.top_k)
    run_locked("Ridge", {"lambda": lam, "fit": "train gold pairs",
                         "n_pairs": int(len(pairs_q))}, rk)

    # ---------------- SkillDOC with gold anchors (oracle) ----------------
    V_gold = skilldoc_fit(skill_c, query_c, train_idx, K_star, rank_star,
                          args.seed, gold_sets=gold_sets)
    rk = retrieve_topk(apply_proj(query_c[test_idx], V_gold),
                       apply_proj(skill_c, V_gold), args.top_k)
    run_locked("SkillDOC (gold anchors)",
               {"K": K_star, "proj_rank": rank_star,
                "anchors": "gold skills (ORACLE)"}, rk)

    # ---------------------------------------------------------------- out --
    output = {
        "canonical_protocol": {
            "dataset": "SkillRet",
            "split_manifest": os.path.abspath(SPLIT_PATH),
            "split": {k: len(v) for k, v in
                      [("train", manifest["train_indices"]),
                       ("dev", manifest["dev_indices"]),
                       ("test", manifest["test_indices"])]},
            "selection_rule": "dev R@10 (tie-break dev MAP); test run once",
            "candidate_pool": f"all {len(skill_ids)} skills",
            "model_version": export_cfg.get("model_path"),
            "embedding_dim": int(skill_emb.shape[1]),
            "embedding_hashes": hashes,
        },
        "test_query_ids": test_qids,
        "dev_selection": dev_table,
        "test_results": test_results,
        "per_query": per_query,
    }
    os.makedirs(os.path.dirname(OUTPUT_PATH), exist_ok=True)
    with open(OUTPUT_PATH, "w") as f:
        json.dump(output, f)
    print(f"\nSaved to {OUTPUT_PATH} "
          f"({os.path.getsize(OUTPUT_PATH)/1e6:.1f} MB, "
          f"{time.time()-t_start:.0f}s total)")

    print("\n" + "=" * 96)
    print(f"{'method':<30} {'category':<20} {'MAP':>6} {'R@1':>6} "
          f"{'R@10':>6} {'R@20':>6} {'macro-R@10':>10}")
    print("-" * 96)
    for name, r in test_results.items():
        m, macro = r["metrics"], r["macro_domain"]
        print(f"{name:<30} {r['category']:<20} {m['MAP']*100:>6.2f} "
              f"{m['R@1']*100:>6.2f} {m['R@10']*100:>6.2f} "
              f"{m['R@20']*100:>6.2f} {macro['R@10']*100:>10.2f}")
    print("=" * 96)

    print("\nPer-domain R@10 (SkillDOC vs Raw):")
    for ds in sorted(test_results["SkillDOC"]["per_domain"]):
        a = test_results["SkillDOC"]["per_domain"][ds]["R@10"]
        b = test_results["Raw"]["per_domain"].get(ds, {}).get("R@10", 0)
        print(f"  {ds:<16} SkillDOC {a*100:6.2f}  Raw {b*100:6.2f}  "
              f"delta {(a-b)*100:+6.2f}")


if __name__ == "__main__":
    main()
