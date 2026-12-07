#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
E11: leave-one-domain-out (LODO) cross-domain transfer test.

For each domain d (from the canonical split):
  calibration queries = TRAIN queries from all domains EXCEPT d
  evaluation queries   = TEST queries from domain d ONLY
K-Means is re-fitted on the reduced calibration set (K capped by cluster
count feasibility). Compared against in-domain calibration (standard
SkillDOC, same K/R, all TRAIN queries) and Raw.

Reports per-held-out-domain R@10/R@1/MAP plus the mean over domains and
the in-domain reference. A small drop (LODO ~= in-domain) means the
learned geometry transfers across domains.

Usage:
  python -m experiments.canonical_lodo --emb-dir embeddings_sra \
      --split-file splits/sra_canonical.json \
      --canonical results/canonical_sra.json \
      --output results/lodo_sra.json
"""

import argparse
import contextlib
import io
import json

import numpy as np

from calibration_pipeline import (
    build_gold_sets, evaluate_retrieval, fit_query_clusters,
    l2_normalize_rows, load_embeddings, retrieve_topk,
)


def fit_directions(skill_c, query_c, cal_idx, K, rank, seed):
    with contextlib.redirect_stdout(io.StringIO()):
        labels, _ = fit_query_clusters(query_c, cal_idx, K, seed)
    s_norm = l2_normalize_rows(skill_c.astype(np.float32))
    Vcs = []
    for c in range(K):
        members = cal_idx[labels[cal_idx] == c]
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


def proj(X, V):
    return X - (X @ V) @ V.T


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--emb-dir", required=True)
    parser.add_argument("--split-file", required=True)
    parser.add_argument("--canonical", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--top-k", type=int, default=1000)
    args = parser.parse_args()

    skill_emb, query_emb, skill_ids, query_meta = load_embeddings(args.emb_dir)
    gold_sets, ds_labels = build_gold_sets(query_meta, skill_ids)
    with open(args.split_file) as f:
        manifest = json.load(f)
    with open(args.canonical) as f:
        canon = json.load(f)
    cfg = canon["test_results"]["SkillDOC"]["config"]
    K, R = cfg["K"], cfg["proj_rank"]

    train_idx = np.array(manifest["train_indices"])
    test_idx = np.array(manifest["test_indices"])
    train_ds = np.array([ds_labels[i] for i in train_idx])
    test_ds = np.array([ds_labels[i] for i in test_idx])
    domains = sorted(set(test_ds.tolist()))
    print(f"LODO: {args.emb_dir}, K={K}, R={R}, "
          f"{len(domains)} domains, seed={args.seed}")

    mu_s = skill_emb.mean(axis=0).astype(np.float64)
    skill_c = (skill_emb - mu_s).astype(np.float64)
    query_c = (query_emb - mu_s).astype(np.float64)

    results = {}
    for d in domains:
        # evaluation: test queries of domain d
        te = test_idx[test_ds == d]
        gold = [gold_sets[i] for i in te]
        ds = [ds_labels[i] for i in te]
        if not any(g for g in gold):
            continue
        # calibration: train queries NOT in domain d
        cal = train_idx[train_ds != d]
        # in-domain reference: all train queries
        V_in = fit_directions(skill_c, query_c, train_idx, K, R, args.seed)
        V_out = fit_directions(skill_c, query_c, cal, K, R, args.seed)

        entry = {}
        rk = retrieve_topk(query_emb[te].astype(np.float64), skill_emb,
                            args.top_k)
        entry["raw"] = evaluate_retrieval(rk, gold, ds)["OVERALL"]["R@10"]
        if V_in is not None:
            rk = retrieve_topk(proj(query_c[te], V_in),
                               proj(skill_c, V_in), args.top_k)
            entry["indomain"] = evaluate_retrieval(
                rk, gold, ds)["OVERALL"]["R@10"]
        if V_out is not None:
            rk = retrieve_topk(proj(query_c[te], V_out),
                               proj(skill_c, V_out), args.top_k)
            entry["lodo"] = evaluate_retrieval(
                rk, gold, ds)["OVERALL"]["R@10"]
        results[d] = {"n_test": int(len(te)),
                      "n_calibration": int(len(cal)),
                      **{k: float(v) for k, v in entry.items()}}
        print(f"  {d:<16} n={len(te):<5} raw={entry['raw']*100:6.2f} "
              f"indomain={entry.get('indomain', float('nan'))*100:6.2f} "
              f"lodo={entry.get('lodo', float('nan'))*100:6.2f}")

    # aggregate
    agg = {}
    for key in ("raw", "indomain", "lodo"):
        vals = [r[key] for r in results.values() if key in r]
        agg[key] = {"mean_R@10": float(np.mean(vals)),
                    "n_domains": len(vals)}
    print(f"\nmacro over {len(results)} held-out domains:")
    print(f"  raw      {agg['raw']['mean_R@10']*100:.2f}")
    print(f"  indomain {agg['indomain']['mean_R@10']*100:.2f}")
    print(f"  lodo     {agg['lodo']['mean_R@10']*100:.2f}")
    drop = (agg["indomain"]["mean_R@10"] - agg["lodo"]["mean_R@10"]) * 100
    print(f"  LODO drop: {-drop:+.2f}pp "
          f"(lodo vs indomain; negative = transfer gain)")

    with open(args.output, "w") as f:
        json.dump({"dataset": args.emb_dir, "K": K, "R": R,
                   "seed": args.seed, "per_domain": results,
                   "macro": agg}, f, indent=1)
    print(f"Saved to {args.output}")


if __name__ == "__main__":
    main()
