#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Canonical ablation suite (SkillDOC).

Runs on a fixed canonical split (train/dev/test manifest). All fitting
uses TRAIN queries only; every configuration is evaluated once on the
fixed TEST queries. Dev was used only to lock the main configuration
(K*, R*) in canonical_sra.py / canonical_skillret.py.

Experiment matrix
-----------------
  raw                    : raw dense cosine
  centering              : skill-mean centering only
  global_offset          : K=1 union residual projection (no clustering)
  abtt_npc{1,2,3}        : All-but-the-Top (centered, fit on skills+train)
  whitening              : ZCA whitening
  percluster_K*R*        : per-cluster projection (K indices, ablation)
  union_K*R*             : main SkillDOC (union projection)
  nocenter_K*R*          : union projection WITHOUT Step-1 centering
  gold_K*R*              : union projection with gold-anchor residuals
                           (supervised/oracle upper bound)
  K sweep / R sweep / train-ratio sweep : at the locked other axis
  5 random seeds         : KMeans random_state only (split stays fixed)

Diagnostics reported
--------------------
  pseudo top-1 hit rate (train), residual eigenvalue spectrum per cluster,
  cluster stability (ARI across seeds), subspace principal angles between
  cluster subspaces, distinct top-1 / Gini / top-10 hub share, and
  group breakdowns (query length, gold-skill length, domain difficulty).
  Paired bootstrap CIs compare SkillDOC against the offline baselines.

Usage:
  python -m experiments.canonical_ablation --emb-dir embeddings_sra \
      --split-file splits/sra_canonical.json \
      --canonical results/canonical_sra.json \
      --output results/ablation_sra.json
"""

import argparse
import contextlib
import io
import json
import os
import time

import numpy as np

from calibration_pipeline import (
    build_gold_sets, evaluate_retrieval, fit_query_clusters,
    l2_normalize_rows, load_embeddings, retrieve_topk,
)

SEEDS = [42, 0, 1, 2, 7]
N_BOOTSTRAP = 10000


# ------------------------------------------------------------------ core ---

def fit_clusters(query_c, train_idx, K, seed):
    with contextlib.redirect_stdout(io.StringIO()):
        labels, km = fit_query_clusters(query_c, train_idx, K, seed)
    return labels, km


def per_cluster_directions(skill_c, query_c, train_idx, labels, K, rank,
                           gold_sets=None, oracle=False):
    """Per-cluster Vc + diagnostics (eigenvalue spectrum, hit rate).

    gold_sets is always accepted for the pseudo top-1 hit-rate diagnostic;
    anchors are replaced by gold skills only when oracle=True.
    """
    s_norm = l2_normalize_rows(skill_c.astype(np.float32))
    Vcs, diags = [], []
    for c in range(K):
        members = train_idx[labels[train_idx] == c]
        if len(members) < rank + 2:
            continue
        q_tr = query_c[members]
        qn = l2_normalize_rows(q_tr.astype(np.float32))
        sims = qn @ s_norm.T
        top1 = np.argmax(sims, axis=1)
        hit = None
        if gold_sets is not None:
            hit = float(np.mean([top1[i] in gold_sets[members[i]]
                                 for i in range(len(members))]))
        if oracle and gold_sets is not None:
            # replace pseudo anchors with the most similar gold skill
            top1 = np.full(len(members), -1, dtype=np.int64)
            for i, qi in enumerate(members):
                golds = gold_sets[qi]
                if golds:
                    golds = np.array(sorted(golds))
                    gs = qn[i:i + 1] @ s_norm[golds].T
                    top1[i] = golds[np.argmax(gs[0])]
            ok = top1 >= 0
            q_tr, top1 = q_tr[ok], top1[ok]
            if len(top1) < rank + 1:
                continue
        resid = q_tr - skill_c[top1]
        cov = resid.T @ resid / len(resid)
        evals, evecs = np.linalg.eigh(cov)
        order = np.argsort(evals)[::-1]
        evals, evecs = evals[order], evecs[:, order]
        Vcs.append(evecs[:, :rank])
        diags.append({
            "cluster": int(c),
            "n_train": int(len(resid)),
            "top10_eigenvalues": [float(x) for x in evals[:10]],
            "captured_energy_ratio": float(
                evals[:rank].sum() / max(np.trace(cov), 1e-12)),
            "pseudo_top1_hit_rate": hit,
        })
    return Vcs, diags


def union_basis(Vcs):
    V_all = np.hstack(Vcs)
    U, sv, _ = np.linalg.svd(V_all, full_matrices=False)
    keep = sv > max(np.finfo(np.float32).eps * max(V_all.shape) * sv[0],
                    1e-7)
    return U[:, keep]


def proj(X, V):
    return X - (X @ V) @ V.T


def skilldoc_rankings(skill_c, query_c, train_idx, test_idx, K, rank, seed,
                      top_k, gold_sets=None, percluster=False,
                      train_subset=None, oracle=False):
    """Fit + retrieve. Returns (rankings, diagnostics)."""
    tr = train_idx if train_subset is None else train_subset
    labels, km = fit_clusters(query_c, tr, K, seed)
    Vcs, diags = per_cluster_directions(skill_c, query_c, tr, labels, K,
                                        rank, gold_sets=gold_sets,
                                        oracle=oracle)
    if percluster:
        # K per-cluster indices: assign test queries via KMeans centers
        # (Euclidean, replicating km.predict).
        q_te = query_c[test_idx]
        qn_te = l2_normalize_rows(q_te.astype(np.float32))
        centers = km.cluster_centers_.astype(np.float32)
        c_sq = (centers ** 2).sum(axis=1)
        d2 = 1.0 + c_sq[None, :] - 2.0 * (qn_te @ centers.T)
        assign = np.argmin(d2, axis=1)
        rankings = np.empty((len(test_idx), top_k), dtype=np.int64)
        for c, Vc in enumerate(Vcs):
            rows = np.where(assign == c)[0]
            if len(rows) == 0:
                continue
            rk = retrieve_topk(proj(q_te[rows], Vc), proj(skill_c, Vc),
                               top_k)
            rankings[rows] = rk
        # clusters dropped for insufficient train -> fallback union
        covered = np.zeros(len(test_idx), dtype=bool)
        for c, Vc in enumerate(Vcs):
            covered |= (assign == c)
        if not covered.all():
            V = union_basis(Vcs)
            rk = retrieve_topk(proj(q_te[~covered], V), proj(skill_c, V),
                               top_k)
            rankings[~covered] = rk
        return rankings, diags
    V = union_basis(Vcs)
    rk = retrieve_topk(proj(query_c[test_idx], V), proj(skill_c, V),
                       top_k)
    return rk, diags


# -------------------------------------------------------------- analysis ---

def gini(x):
    x = np.sort(np.asarray(x, dtype=np.float64))
    n = len(x)
    if n == 0 or x.sum() == 0:
        return 0.0
    return float((2 * np.arange(1, n + 1) - n - 1).dot(x) / (n * x.sum()))


def hubness_stats(rankings, top_k_listed=10):
    top1 = rankings[:, 0]
    distinct_top1 = int(len(np.unique(top1)))
    flat = rankings[:, :top_k_listed].ravel()
    counts = np.bincount(flat, minlength=rankings.max() + 1)
    g = gini(counts[counts > 0])
    order = np.argsort(counts)[::-1]
    hub_share = float(counts[order[:10]].sum() / counts.sum())
    return {"distinct_top1": distinct_top1,
            "gini_top10": g, "top10_hub_share": hub_share}


def principal_angles(V1, V2):
    sv = np.linalg.svd(V1.T @ V2, compute_uv=False)
    return np.degrees(np.arccos(np.clip(sv, -1, 1)))


def paired_bootstrap(per_q_a, per_q_b, n_boot=N_BOOTSTRAP, seed=0):
    """CI for mean(a - b) via paired bootstrap over test queries."""
    rng = np.random.RandomState(seed)
    d = np.asarray(per_q_a) - np.asarray(per_q_b)
    n = len(d)
    idx = rng.randint(0, n, size=(n_boot, n))
    means = d[idx].mean(axis=1)
    lo, hi = np.percentile(means, [2.5, 97.5])
    p = 2 * min((means <= 0).mean(), (means >= 0).mean())
    return {"mean_diff": float(d.mean()), "ci95": [float(lo), float(hi)],
            "p_value": float(max(p, 1.0 / n_boot))}


# ------------------------------------------------------------------ main ---

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--emb-dir", required=True)
    parser.add_argument("--split-file", required=True)
    parser.add_argument("--canonical", required=True,
                        help="canonical results JSON (for locked K*/R*)")
    parser.add_argument("--output", required=True)
    parser.add_argument("--top-k", type=int, default=1000)
    parser.add_argument("--k-sweep", default="1,2,4,6,8,13,20")
    parser.add_argument("--r-sweep", default="1,2,3,5,8")
    parser.add_argument("--ratio-sweep", default="0.25,0.5,0.75,1.0")
    args = parser.parse_args()
    k_sweep = [int(x) for x in args.k_sweep.split(",")]
    r_sweep = [int(x) for x in args.r_sweep.split(",")]
    ratio_sweep = [float(x) for x in args.ratio_sweep.split(",")]

    t0 = time.time()
    skill_emb, query_emb, skill_ids, query_meta = load_embeddings(args.emb_dir)
    gold_sets, ds_labels = build_gold_sets(query_meta, skill_ids)
    with open(args.split_file) as f:
        manifest = json.load(f)
    with open(args.canonical) as f:
        canon = json.load(f)
    cfg = canon["test_results"]["SkillDOC"]["config"]
    K_STAR, R_STAR = cfg["K"], cfg["proj_rank"]

    train_idx = np.array(manifest["train_indices"])
    test_idx = np.array(manifest["test_indices"])
    test_qids = [manifest["query_ids"][i] for i in test_idx]
    test_gold = [gold_sets[i] for i in test_idx]
    test_ds = [ds_labels[i] for i in test_idx]
    n_test = len(test_idx)
    print(f"dataset={args.emb_dir}  K*={K_STAR} R*={R_STAR}  "
          f"train={len(train_idx)} test={n_test}")

    # groups: query length / gold-skill length / domain difficulty
    skill_texts = json.load(open(os.path.join(args.emb_dir,
                                               "skill_texts.json")))
    q_len = np.array([len(str(query_meta[i]["question"]))
                      for i in test_idx])
    gold_len = np.array([np.mean([len(skill_texts[g]) for g in gold_sets[i]])
                         if gold_sets[i] else 0 for i in test_idx])

    def tercile_bin(x, name):
        q1, q2 = np.percentile(x, [33.3, 66.7])
        return np.where(x <= q1, f"{name}_short",
                        np.where(x <= q2, f"{name}_mid", f"{name}_long"))

    # domain difficulty from RAW per-domain R@10 (independent of any method)
    raw_domain = {}
    rk_raw = retrieve_topk(query_emb[test_idx].astype(np.float64), skill_emb,
                           args.top_k)
    full_raw, det_raw = evaluate_retrieval(
        rk_raw, test_gold, test_ds, query_ids=test_qids,
        return_details=True, include_macro_dataset=True)
    for ds, m in full_raw.items():
        if ds not in ("OVERALL", "MACRO_DATASET"):
            raw_domain[ds] = m["R@10"]
    dom_rank = sorted(raw_domain, key=lambda d: raw_domain[d])
    third = max(1, len(dom_rank) // 3)
    diff_label = {d: ("hard" if d in dom_rank[:third] else
                      "easy" if d in dom_rank[-third:] else "medium")
                  for d in dom_rank}
    domain_group = [diff_label[d] for d in test_ds]

    group_labels = {
        "query_length": tercile_bin(q_len, "qlen").tolist(),
        "gold_skill_length": tercile_bin(gold_len, "slen").tolist(),
        "domain_difficulty": domain_group,
    }

    # spaces
    mu_s = skill_emb.mean(axis=0).astype(np.float64)
    skill_c = (skill_emb - mu_s).astype(np.float64)
    query_c = (query_emb - mu_s).astype(np.float64)

    # ABTT / Whitening bases (fit: centered skills + TRAIN queries)
    fit_pool = np.vstack([skill_c, query_c[train_idx]])
    evals, evecs = np.linalg.eigh(np.cov(fit_pool.T))
    order = np.argsort(evals)[::-1]
    evals, evecs = evals[order], evecs[:, order]

    def abtt(X, npc):
        return X - (X @ evecs[:, :npc]) @ evecs[:, :npc].T

    W_zca = evecs @ np.diag(1.0 / np.sqrt(evals + 1e-8)) @ evecs.T

    results = {}       # config name -> {metrics, macro, per_query key stats}
    per_query_store = {}
    diagnostics = {"locked_config": {"K": K_STAR, "R": R_STAR},
                  "residual_spectrum": [], "pseudo_hit_rate": [],
                  "cluster_stability": {}, "principal_angles": {},
                  "hubness": {}}

    def evaluate(name, rankings, keep_per_query=False, extra=None):
        full, det = evaluate_retrieval(
            rankings, test_gold, test_ds, query_ids=test_qids,
            return_details=True, include_macro_dataset=True,
            group_labels=group_labels)
        m = full["OVERALL"]
        gm = det.get("group_metrics", {})
        entry = {"metrics": {k: m[k] for k in
                             ("MAP", "MRR@10", "R@1", "R@10", "R@50",
                              "nDCG@10")},
                 "macro_R@10": full["MACRO_DATASET"]["R@10"],
                 "per_domain_R@10": {ds: full[ds]["R@10"]
                                     for ds in full
                                     if ds not in ("OVERALL",
                                                   "MACRO_DATASET")},
                 "groups": {g: {lab: vals["R@10"] for lab, vals in
                                gm.get(g, {}).items()}
                            for g in group_labels}}
        if extra:
            entry["extra"] = extra
        results[name] = entry
        if keep_per_query:
            per_query_store[name] = {
                "R@10": list(det["metric_arrays"]["R@10"]),
                "AP": list(det["metric_arrays"]["MAP"])}
        print(f"  {name:<26} R@10={m['R@10']*100:6.2f} "
              f"MAP={m['MAP']*100:6.2f} R@1={m['R@1']*100:6.2f} "
              f"R@50={m['R@50']*100:6.2f} nDCG@10={m['nDCG@10']*100:6.2f} "
              f"macro={full['MACRO_DATASET']['R@10']*100:6.2f}")

    # ---------------- fixed offline baselines ----------------
    evaluate("raw", rk_raw, keep_per_query=True)
    evaluate("centering", retrieve_topk(query_c[test_idx], skill_c,
                                        args.top_k), keep_per_query=True)
    for npc in (1, 2, 3):
        evaluate(f"abtt_npc{npc}",
                 retrieve_topk(abtt(query_c[test_idx], npc),
                              abtt(skill_c, npc), args.top_k),
                 keep_per_query=(npc == 1))
    evaluate("whitening",
             retrieve_topk(query_c[test_idx] @ W_zca, skill_c @ W_zca,
                           args.top_k), keep_per_query=True)

    # ---------------- SkillDOC main + variants (5 seeds) ----------------
    def run_seed_sweep(name_fn, fit_fn, seeds=SEEDS):
        acc = {}
        for seed in seeds:
            rk, diags = fit_fn(seed)
            full, det = evaluate_retrieval(
                rk, test_gold, test_ds, query_ids=test_qids,
                return_details=True, include_macro_dataset=True)
            m = full["OVERALL"]
            key = name_fn(seed)
            acc[key] = {"metrics": {k: m[k] for k in
                                    ("MAP", "MRR@10", "R@1", "R@10",
                                     "R@50", "nDCG@10")},
                        "macro_R@10": full["MACRO_DATASET"]["R@10"],
                        "seed": seed}
            if seed == SEEDS[0]:
                diagnostics["residual_spectrum"] = diags
                diagnostics["pseudo_hit_rate"] = [
                    d["pseudo_top1_hit_rate"] for d in diags]
            print(f"  {key:<26} R@10={m['R@10']*100:6.2f} "
                  f"(seed {seed})")
        return acc

    print("\n[union main (5 seeds)]")
    union_runs = run_seed_sweep(
        lambda s: f"union_K{K_STAR}R{R_STAR}_s{s}",
        lambda s: skilldoc_rankings(skill_c, query_c, train_idx, test_idx,
                                    K_STAR, R_STAR, s, args.top_k,
                                    gold_sets=gold_sets))
    # keep per-query of seed 42 for bootstrap
    rk_main, _ = skilldoc_rankings(skill_c, query_c, train_idx, test_idx,
                                    K_STAR, R_STAR, SEEDS[0], args.top_k,
                                    gold_sets=gold_sets)
    evaluate(f"union_K{K_STAR}R{R_STAR}", rk_main, keep_per_query=True,
             extra={"seeds_R@10": [v["metrics"]["R@10"]
                                    for v in union_runs.values()]})

    print("\n[per-cluster variant (5 seeds)]")
    pc_runs = run_seed_sweep(
        lambda s: f"percluster_K{K_STAR}R{R_STAR}_s{s}",
        lambda s: skilldoc_rankings(skill_c, query_c, train_idx, test_idx,
                                    K_STAR, R_STAR, s, args.top_k,
                                    gold_sets=gold_sets, percluster=True))
    rk_pc, _ = skilldoc_rankings(skill_c, query_c, train_idx, test_idx,
                                 K_STAR, R_STAR, SEEDS[0], args.top_k,
                                 gold_sets=gold_sets, percluster=True)
    evaluate(f"percluster_K{K_STAR}R{R_STAR}", rk_pc,
             extra={"seeds_R@10": [v["metrics"]["R@10"]
                                   for v in pc_runs.values()]})

    print("\n[global offset (K=1, 5 seeds)]")
    go_runs = run_seed_sweep(
        lambda s: f"global_R{R_STAR}_s{s}",
        lambda s: skilldoc_rankings(skill_c, query_c, train_idx, test_idx,
                                    1, R_STAR, s, args.top_k,
                                    gold_sets=gold_sets))

    print("\n[no-centering union (5 seeds)]")
    nc_runs = run_seed_sweep(
        lambda s: f"nocenter_K{K_STAR}R{R_STAR}_s{s}",
        lambda s: skilldoc_rankings(skill_emb.astype(np.float64),
                                    query_emb.astype(np.float64),
                                    train_idx, test_idx, K_STAR, R_STAR, s,
                                    args.top_k, gold_sets=gold_sets))

    print("\n[gold anchors (5 seeds, oracle)]")
    gold_runs = run_seed_sweep(
        lambda s: f"gold_K{K_STAR}R{R_STAR}_s{s}",
        lambda s: skilldoc_rankings(skill_c, query_c, train_idx, test_idx,
                                    K_STAR, R_STAR, s, args.top_k,
                                    gold_sets=gold_sets, oracle=True))
    rk_gold, _ = skilldoc_rankings(skill_c, query_c, train_idx, test_idx,
                                   K_STAR, R_STAR, SEEDS[0], args.top_k,
                                   gold_sets=gold_sets, oracle=True)
    evaluate(f"gold_K{K_STAR}R{R_STAR}", rk_gold,
             extra={"seeds_R@10": [v["metrics"]["R@10"]
                                   for v in gold_runs.values()]})

    # ---------------- K sweep / R sweep / ratio sweep (seed 42) ----------
    print("\n[K sweep]")
    for K in k_sweep:
        if K == K_STAR:
            continue
        rk, _ = skilldoc_rankings(skill_c, query_c, train_idx, test_idx, K,
                                  R_STAR, SEEDS[0], args.top_k)
        evaluate(f"union_K{K}R{R_STAR}", rk)
    print("\n[R sweep]")
    for R in r_sweep:
        if R == R_STAR:
            continue
        rk, _ = skilldoc_rankings(skill_c, query_c, train_idx, test_idx,
                                  K_STAR, R, SEEDS[0], args.top_k)
        evaluate(f"union_K{K_STAR}R{R}", rk)
    print("\n[train-ratio sweep]")
    for ratio in ratio_sweep:
        rng = np.random.RandomState(42)
        sub = train_idx[rng.rand(len(train_idx)) < ratio] \
            if ratio < 1.0 else train_idx
        rk, _ = skilldoc_rankings(skill_c, query_c, sub, test_idx, K_STAR,
                                  R_STAR, SEEDS[0], args.top_k)
        evaluate(f"trainratio{ratio}_K{K_STAR}R{R_STAR}", rk,
                 extra={"n_train": int(len(sub))})

    # ---------------- diagnostics ----------------
    # cluster stability: ARI between seeds (labels over ALL queries)
    from sklearn.metrics import adjusted_rand_score
    seed_labels = []
    for seed in SEEDS:
        labels, _ = fit_clusters(query_c, train_idx, K_STAR, seed)
        seed_labels.append(labels)
    aris = []
    for i in range(len(SEEDS)):
        for j in range(i + 1, len(SEEDS)):
            aris.append(adjusted_rand_score(seed_labels[i],
                                            seed_labels[j]))
    diagnostics["cluster_stability"] = {
        "pairwise_ARI_mean": float(np.mean(aris)),
        "pairwise_ARI_min": float(np.min(aris)),
        "pairwise_ARI_max": float(np.max(aris))}

    # principal angles between per-cluster subspaces (seed 42)
    labels0 = seed_labels[0]
    Vcs, _ = per_cluster_directions(skill_c, query_c, train_idx, labels0,
                                    K_STAR, R_STAR)
    angles = []
    for i in range(len(Vcs)):
        for j in range(i + 1, len(Vcs)):
            angles.extend(principal_angles(Vcs[i], Vcs[j]).tolist())
    diagnostics["principal_angles"] = {
        "mean_deg": float(np.mean(angles)),
        "min_deg": float(np.min(angles)),
        "max_deg": float(np.max(angles)),
        "all": [round(a, 2) for a in angles]}

    # hubness for main methods
    for name, rk in [("raw", rk_raw), ("centering",
                                       retrieve_topk(query_c[test_idx],
                                                     skill_c, args.top_k)),
                     ("union_main", rk_main), ("gold", rk_gold),
                     ("percluster", rk_pc)]:
        diagnostics["hubness"][name] = hubness_stats(rk)

    # ---------------- paired bootstrap ----------------
    print("\n[paired bootstrap (10k resamples)]")
    boot = {}
    for base in ("raw", "centering", "abtt_npc1", "whitening"):
        for metric in ("R@10", "AP"):
            boot[f"union_vs_{base}_{metric}"] = paired_bootstrap(
                per_query_store[f"union_K{K_STAR}R{R_STAR}"][metric],
                per_query_store[base][metric])
        print(f"  union vs {base:<10} "
              f"ΔR@10={boot[f'union_vs_{base}_R@10']['mean_diff']*100:+.2f}pp "
              f"CI95=[{boot[f'union_vs_{base}_R@10']['ci95'][0]*100:+.2f}, "
              f"{boot[f'union_vs_{base}_R@10']['ci95'][1]*100:+.2f}] "
              f"p={boot[f'union_vs_{base}_R@10']['p_value']:.4f}")

    output = {
        "protocol": "canonical ablation (fixed split; fitting on train; "
                    "evaluation once per config on fixed test)",
        "emb_dir": args.emb_dir,
        "split_file": os.path.abspath(args.split_file),
        "locked_config": {"K": K_STAR, "R": R_STAR},
        "seeds": SEEDS,
        "n_train": int(len(train_idx)), "n_test": int(n_test),
        "results": results,
        "seed_runs": {"union": union_runs, "percluster": pc_runs,
                      "global": go_runs, "nocenter": nc_runs,
                      "gold": gold_runs},
        "diagnostics": diagnostics,
        "bootstrap": boot,
    }
    os.makedirs(os.path.dirname(args.output), exist_ok=True)
    with open(args.output, "w") as f:
        json.dump(output, f, indent=1)
    print(f"\nSaved to {args.output} "
          f"({os.path.getsize(args.output)/1e6:.1f} MB, "
          f"{time.time()-t0:.0f}s)")


if __name__ == "__main__":
    main()
