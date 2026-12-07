#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
M7 (rebuttal): CBIE baseline — Cluster-Based Isotropy Enhancement
(Rajaee & Pilehvar, "A Cluster-based Approach for Improving Isotropy in
Contextual Embedding Space", ACL-IJCNLP 2021 short), adapted to skill
retrieval and run under the canonical protocol.

Official algorithm (github.com/Sara-Rajaee/clusterbased_isotropy_enhancement,
src/Clusterbased_isotropy_enhancement.ipynb, function ``cluster_based``):
  1. k-means clustering of the representations into K clusters;
  2. per cluster: subtract the cluster mean μ_c;
  3. per cluster: PCA on the zero-mean members, remove the projection on
     the top-R principal components:
        x' = (x − μ_c) − P_c P_cᵀ (x − μ_c)

Retrieval adaptation (deployment-legal, no test data at fit time):
  - global skill-mean centering first (shared Step 1 of the benchmark;
    CBIE is applied on top, exactly how the ABTT/Whitening rows of the
    canonical tables are produced);
  - fit pool (offline, TRAIN split only):
      both  = centered skills + train queries  (same data budget as the
              ABTT/Whitening/SkillDOC canonical rows; default)
      skills = centered skills only
  - K-means (seed 42, n_init=10) on the L2-normalized centered pool —
    identical clustering convention as calibration_pipeline.fit_query_clusters;
  - per cluster: μ_c in the centered (unnormalized) space + the singular
    basis of the zero-mean members (official recipe);
  - every skill is transformed by its own cluster's (μ_c, P_c);
  - dev/test queries are assigned to the nearest centroid (cosine on the
    normalized centered space) and transformed with that cluster's
    (μ_c, P_c);
  - cosine retrieval.

Protocol (identical to canonical_skillret.py / canonical_sra.py):
  fixed canonical split manifest, all fitting on TRAIN only, hyper-
  parameters selected on DEV only (dev R@10, tie-break dev MAP), TEST run
  ONCE with the locked setting. Dev grid = fit_on ∈ {both, skills} ×
  K_GRID × R_GRID — a strictly LARGER tuning budget than SkillDOC's own
  K×rank dev sweep, so the baseline cannot be accused of under-tuning.

References on the same run: Raw and Centering (integrity-checked against
the canonical result files). SkillDOC is compared via paired bootstrap
(10k resamples, seed 0 — same procedure as canonical_bootstrap.py) on the
shared test query ids.

Method labels (protocol D1): post-hoc, training-label-free, no lexical
index, no query-time LLM, no reranker, no extra parameters at query time
beyond the locked offline transform.

Output: results/m7_cbie_{skillret,sra}.json (+ run_registry.json update).

Usage:
  python -m experiments.m7_cbie --dataset all        # both benchmarks
  python -m experiments.m7_cbie --dataset sra
  python -m experiments.m7_cbie --dataset skillret
  python -m experiments.m7_cbie --dataset sra --smoke --no-registry   # quick check

CPU-only (post-hoc linear algebra); no GPU required.
"""

import argparse
import hashlib
import json
import os
import time
from datetime import datetime

import numpy as np

from calibration_pipeline import (
    build_gold_sets, evaluate_retrieval, l2_normalize_rows, load_embeddings,
    retrieve_topk,
)
from .canonical_bootstrap import METRICS as BOOT_METRICS, aligned_records, \
    paired_bootstrap

SEED = 42
TOPK = 1000
R_GRID = [1, 2, 3, 5, 8]
FIT_ONS = ["both", "skills"]

# K grids mirror the SkillDOC dev sweep of each benchmark's canonical script
DATASETS = {
    "skillret": {
        "emb_dir": "embeddings_skillret",
        "split": "splits/skillret_canonical.json",
        "output": "results/m7_cbie_skillret.json",
        "canonical": "results/canonical_skillret.json",
        "k_grid": [4, 6, 8, 13, 16, 20],
    },
    "sra": {
        "emb_dir": "embeddings_sra",
        "split": "splits/sra_canonical.json",
        "output": "results/m7_cbie_sra.json",
        "canonical": "results/canonical_sra.json",
        "k_grid": [6, 8, 13, 16, 20],
    },
}

CATEGORY = "offline_inductive"
LABELS = {
    "training_labels": False,
    "query_time_llm": False,
    "lexical_index": False,
    "reranker": False,
    "extra_parameters": False,
    "post_hoc": True,
}


# ----------------------------------------------------------------- CBIE ---

def fit_cbie(pool_c, K, seed=SEED, verbose=True):
    """K-means the centered fit pool; per cluster compute μ_c (centered
    space) and the full singular basis of the zero-mean members.

    Returns dict with km (fitted KMeans), mus [K, D], vt [K, D', D']
    (right singular vectors, rows sorted by descending singular value),
    labels of the pool, and diagnostics.
    """
    from sklearn.cluster import KMeans

    D = pool_c.shape[1]
    pool_n = l2_normalize_rows(pool_c.astype(np.float32))
    km = KMeans(n_clusters=K, random_state=seed, n_init=10)
    km.fit(pool_n)
    labels = km.labels_

    mus = np.zeros((K, D), dtype=np.float64)
    vt = [np.zeros((0, D), dtype=np.float64) for _ in range(K)]
    sizes, spectra = [], []
    for c in range(K):
        members = pool_c[labels == c]
        sizes.append(int(len(members)))
        if len(members) == 0:
            spectra.append([])
            continue
        mu_c = members.mean(axis=0)
        mus[c] = mu_c
        Xc = members - mu_c
        if len(members) >= 2:
            _, sv, V = np.linalg.svd(Xc, full_matrices=False)
            vt[c] = V
            spectra.append([float(x) for x in sv[:8]])
        else:
            spectra.append([])
    if verbose:
        print(f"  KMeans K={K}: sizes={sizes}")
    return {
        "km": km, "mus": mus, "vt": vt, "labels": labels,
        "diag": {"sizes": sizes, "spectra": spectra},
    }


def cbie_assign(model, X_c):
    """Assign each row to its nearest centroid (cosine on the normalized
    centered space — the same space K-means was fit in)."""
    Xn = l2_normalize_rows(X_c.astype(np.float32))
    return model["km"].predict(Xn)


def cbie_transform(X_c, assign, model, R):
    """Official CBIE transform: x' = (x − μ_c) − P_R P_Rᵀ (x − μ_c),
    where P_R collects the top-R right singular vectors of the assigned
    cluster (clipped to the cluster size)."""
    out = np.empty_like(X_c)
    K = len(model["mus"])
    for c in range(K):
        mask = assign == c
        if not mask.any():
            continue
        X = X_c[mask] - model["mus"][c]
        V = model["vt"][c]
        r = min(R, V.shape[0])
        if r > 0:
            P = V[:r].T
            X = X - (X @ P) @ P.T
        out[mask] = X
    return out


# ------------------------------------------------------------- helpers ---

def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 22), b""):
            h.update(chunk)
    return h.hexdigest()


def update_registry(out_path, config, script_path="experiments/m7_cbie.py",
                    experiment_name="", n_per_query=None):
    """Append/replace an entry for out_path in results/run_registry.json,
    mirroring the existing entry format."""
    reg_path = "results/run_registry.json"
    if not os.path.exists(reg_path):
        print(f"  [registry] {reg_path} not found — skipped")
        return
    with open(reg_path) as f:
        reg = json.load(f)
    data_manifest_sha = None
    for e in reg.get("registry", []):
        if e.get("data_manifest_sha256"):
            data_manifest_sha = e["data_manifest_sha256"]
            break
    result_sha = sha256_file(out_path)
    entry = {
        "run_id": result_sha[:16],
        "result_file": out_path,
        "result_sha256": result_sha,
        "producing_script": script_path,
        "code_sha256": sha256_file(script_path),
        "config_sha256": hashlib.sha256(json.dumps(
            config, sort_keys=True, separators=(",", ":")).encode()).hexdigest(),
        "data_manifest_sha256": data_manifest_sha,
        "per_query_predictions": n_per_query,
        "mtime": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "experiment": experiment_name,
    }
    reg["registry"] = [e for e in reg.get("registry", [])
                       if e.get("result_file") != out_path]
    reg["registry"].append(entry)
    reg.setdefault("code_hashes", {})[script_path] = entry["code_sha256"]
    with open(reg_path, "w") as f:
        json.dump(reg, f, indent=1)
    print(f"  [registry] updated {reg_path} ({out_path})")


# ------------------------------------------------------------- dataset ---

def run_dataset(name, cfg, args):
    print("\n" + "=" * 78)
    print(f"M7 CBIE baseline — {name}")
    print("=" * 78)
    t_start = time.time()

    k_grid = [6] if args.smoke else cfg["k_grid"]
    r_grid = [1, 2] if args.smoke else R_GRID
    fit_ons = ["both"] if args.smoke else FIT_ONS

    skill_emb, query_emb, skill_ids, query_meta = load_embeddings(cfg["emb_dir"])
    gold_sets, ds_labels = build_gold_sets(query_meta, skill_ids)

    with open(cfg["split"]) as f:
        manifest = json.load(f)
    train_idx = np.array(manifest["train_indices"])
    dev_idx = np.array(manifest["dev_indices"])
    test_idx = np.array(manifest["test_indices"])
    query_ids_all = manifest["query_ids"]
    print(f"split: train={len(train_idx)} dev={len(dev_idx)} "
          f"test={len(test_idx)} ({cfg['split']})")

    with open(os.path.join(cfg["emb_dir"], "export_config.json")) as f:
        export_cfg = json.load(f)
    hashes = {
        "skill_embeddings": sha256_file(
            os.path.join(cfg["emb_dir"], "skill_embeddings.npy")),
        "query_embeddings": sha256_file(
            os.path.join(cfg["emb_dir"], "query_embeddings.npy")),
    }

    def gold_ds(idx):
        return [gold_sets[i] for i in idx], [ds_labels[i] for i in idx]

    dev_gold, dev_ds = gold_ds(dev_idx)
    test_gold, test_ds = gold_ds(test_idx)
    dev_qids = [query_ids_all[i] for i in dev_idx]
    test_qids = [query_ids_all[i] for i in test_idx]

    def eval_on(query_mat, skill_mat, gold, ds, qids):
        rk = retrieve_topk(query_mat, skill_mat, args.top_k)
        full, det = evaluate_retrieval(rk, gold, ds, query_ids=qids,
                                       return_details=True,
                                       include_macro_dataset=True)
        return full["OVERALL"], det

    def dev_score(m):
        return (m["R@10"], m["MAP"])

    # shared Step 1: global skill-mean centering (same as canonical scripts)
    mu_s = skill_emb.mean(axis=0).astype(np.float64)
    skill_c = (skill_emb - mu_s).astype(np.float64)
    query_c = (query_emb - mu_s).astype(np.float64)

    test_results, per_query = {}, {}
    dev_table = {}

    def run_locked(method_name, config, rankings):
        full, det = evaluate_retrieval(rankings, test_gold, test_ds,
                                       test_qids, return_details=True,
                                       include_macro_dataset=True)
        m = full["OVERALL"]
        test_results[method_name] = {
            "category": CATEGORY if method_name == "CBIE"
            else "offline_inductive",
            "config": config,
            "metrics": m,
            "macro_domain": full["MACRO_DATASET"],
            "per_domain": {ds: full[ds] for ds in full
                           if ds not in ("OVERALL", "MACRO_DATASET")},
            "stats": det["stats"],
        }
        per_query[method_name] = det["per_query"]
        print(f"  [TEST] {method_name:<12} R@10={m['R@10']*100:6.2f} "
              f"MAP={m['MAP']*100:6.2f} MRR={m['MRR@10']*100:6.2f} "
              f"R@1={m['R@1']*100:6.2f} R@20={m['R@20']*100:6.2f}")

    # ---------------- references: Raw / Centering ----------------
    rk = retrieve_topk(query_emb[test_idx].astype(np.float64), skill_emb,
                       args.top_k)
    run_locked("Raw", {"space": "raw"}, rk)
    rk = retrieve_topk(query_c[test_idx], skill_c, args.top_k)
    run_locked("Centering", {"space": "skill-mean centered"}, rk)

    # integrity check against the canonical run (same embeddings + split)
    integrity = {}
    if os.path.exists(cfg["canonical"]):
        with open(cfg["canonical"]) as f:
            canon = json.load(f)
        for ref in ("Raw", "Centering"):
            if ref in canon.get("test_results", {}):
                a = test_results[ref]["metrics"]["R@10"]
                b = canon["test_results"][ref]["metrics"]["R@10"]
                integrity[ref] = {
                    "canonical_R@10": b, "this_run_R@10": a,
                    "match": bool(abs(a - b) < 1e-9),
                }
                status = "OK" if integrity[ref]["match"] else "MISMATCH!"
                print(f"  [integrity] {ref}: R@10 vs canonical "
                      f"{b*100:.2f} — {status}")

    # ---------------- CBIE dev sweep (fit on TRAIN only) ----------------
    best = None  # (fit_on, K, R, dev_metrics)
    for fit_on in fit_ons:
        if fit_on == "skills":
            pool_c = skill_c
        else:
            pool_c = np.vstack([skill_c, query_c[train_idx]])
        print(f"\n  fit pool ({fit_on}): n={len(pool_c)}")
        for K in k_grid:
            t0 = time.time()
            model = fit_cbie(pool_c, K, args.seed)
            skill_assign = model["km"].predict(
                l2_normalize_rows(skill_c.astype(np.float32)))
            dev_assign = cbie_assign(model, query_c[dev_idx])
            # pre-subtract μ_c once per (fit_on, K); R is then a slice
            skill_mu = np.empty_like(skill_c)
            dev_mu = np.empty_like(query_c[dev_idx])
            for c in range(K):
                sm = skill_assign == c
                dm = dev_assign == c
                skill_mu[sm] = skill_c[sm] - model["mus"][c]
                dev_mu[dm] = query_c[dev_idx][dm] - model["mus"][c]
            for R in r_grid:
                def strip_mu(Xmu, assign):
                    out = np.empty_like(Xmu)
                    for c in range(K):
                        m = assign == c
                        V = model["vt"][c]
                        r = min(R, V.shape[0])
                        X = Xmu[m]
                        if r > 0:
                            P = V[:r].T
                            X = X - (X @ P) @ P.T
                        out[m] = X
                    return out

                m, _ = eval_on(strip_mu(dev_mu, dev_assign),
                               strip_mu(skill_mu, skill_assign),
                               dev_gold, dev_ds, dev_qids)
                dev_table.setdefault(f"CBIE [{fit_on}]", []).append(
                    {"K": K, "R": R,
                     **{k: v for k, v in m.items()
                        if k in ("R@10", "MAP", "MRR@10")}})
                if best is None or dev_score(m) > dev_score(best[3]):
                    best = (fit_on, K, R, m)
            print(f"  K={K} pool fit + {len(r_grid)} R values done in "
                  f"{time.time()-t0:.1f}s")

    fit_on_star, K_star, R_star, best_dev = best
    print(f"\n  CBIE locked: fit_on={fit_on_star}, K={K_star}, R={R_star} "
          f"(dev R@10={best_dev['R@10']*100:.2f}, "
          f"MAP={best_dev['MAP']*100:.2f})")

    # ---------------- CBIE test run (once, locked) ----------------
    if fit_on_star == "skills":
        pool_c = skill_c
    else:
        pool_c = np.vstack([skill_c, query_c[train_idx]])
    model = fit_cbie(pool_c, K_star, args.seed, verbose=False)
    skill_assign = model["km"].predict(
        l2_normalize_rows(skill_c.astype(np.float32)))
    test_assign = cbie_assign(model, query_c[test_idx])
    skill_t = cbie_transform(skill_c, skill_assign, model, R_star)
    query_t = cbie_transform(query_c[test_idx], test_assign, model, R_star)
    rk = retrieve_topk(query_t, skill_t, args.top_k)
    run_locked(
        "CBIE",
        {"fit_on": fit_on_star, "K": K_star, "R": R_star,
         "centering": "skill-mean (Step 1 shared)",
         "fit": "TRAIN split only (skills + train queries)"
                if fit_on_star == "both" else "TRAIN split only (skills)",
         "source": "Rajaee & Pilehvar, ACL 2021 (official recipe)"},
        rk)

    # ---------------- paired bootstrap vs SkillDOC ----------------
    significance = None
    if os.path.exists(cfg["canonical"]):
        with open(cfg["canonical"]) as f:
            canon = json.load(f)
        canon_pq = canon.get("per_query", {})
        if "SkillDOC" in canon_pq and "CBIE" in per_query:
            combined_pq = {"SkillDOC": canon_pq["SkillDOC"],
                           "CBIE": per_query["CBIE"]}
            rows = aligned_records(combined_pq, "SkillDOC", "CBIE")
            comp = {metric: paired_bootstrap(rows, metric)
                    for metric in BOOT_METRICS}
            significance = {"comparison": "SkillDOC − CBIE (paired, "
                                         "n_boot=10000, seed=0)",
                            "n_pairs": len(rows), "metrics": comp}
            m10 = comp["R@10"]["overall"]
            mm = comp["R@10"]["macro_domain"]
            print(f"  [bootstrap] SkillDOC−CBIE dR@10="
                  f"{m10['mean_diff']*100:+.2f}pp "
                  f"CI95=[{m10['ci95'][0]*100:+.2f},"
                  f"{m10['ci95'][1]*100:+.2f}] p={m10['p_value']:.4f} | "
                  f"macro {mm['mean_diff']*100:+.2f}pp "
                  f"p={mm['p_value']:.4f}")

    # ---------------- output ----------------
    output = {
        "canonical_protocol": {
            "dataset": "SkillRet" if name == "skillret" else "SRA-Bench",
            "split_manifest": os.path.abspath(cfg["split"]),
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
        "method": {
            "name": "CBIE — Cluster-Based Isotropy Enhancement",
            "citation": "Rajaee & Pilehvar, ACL-IJCNLP 2021 short",
            "recipe": "k-means (K) → per-cluster mean removal → removal of "
                      "the top-R within-cluster principal components",
            "retrieval_adaptation":
                "clusters fitted offline on the TRAIN-side pool; skills "
                "transformed by their own cluster; dev/test queries "
                "assigned to the nearest centroid and transformed by that "
                "cluster's (mean, PCs); applied on top of global "
                "skill-mean centering; cosine retrieval",
            "trial_budget": (
                f"dev grid fit_on×K×R = {len(fit_ons)}×{len(k_grid)}×"
                f"{len(r_grid)} = {len(fit_ons)*len(k_grid)*len(r_grid)} "
                f"configs (≥ SkillDOC's K×rank dev budget)"),
            "labels": LABELS,
        },
        "test_query_ids": test_qids,
        "dev_selection": dev_table,
        "test_results": test_results,
        "per_query": per_query,
        "integrity_check_vs_canonical": integrity,
        "significance_vs_skilldoc": significance,
    }
    os.makedirs(os.path.dirname(cfg["output"]), exist_ok=True)
    out_path = cfg["output"]
    if args.smoke:
        out_path = out_path.replace("results/",
                                    "results/smoke_")
        os.makedirs(os.path.dirname(out_path), exist_ok=True)
    with open(out_path, "w") as f:
        json.dump(output, f)
    print(f"\nSaved to {out_path} "
          f"({os.path.getsize(out_path)/1e6:.1f} MB, "
          f"{time.time()-t_start:.0f}s total)")

    # ---------------- summary table ----------------
    print("\n" + "=" * 96)
    print(f"[{name}] {'method':<14} {'MAP':>6} {'R@1':>6} {'R@10':>6} "
          f"{'R@20':>6} {'macro-R@10':>10}")
    print("-" * 96)
    rows_summary = list(test_results.items())
    if os.path.exists(cfg["canonical"]):
        with open(cfg["canonical"]) as f:
            canon = json.load(f)
        if "SkillDOC" in canon.get("test_results", {}):
            m = canon["test_results"]["SkillDOC"]["metrics"]
            mac = canon["test_results"]["SkillDOC"]["macro_domain"]
            rows_summary.append((
                "SkillDOC*", {"metrics": m, "macro_domain": mac,
                              "category": "ours (canonical run)"}))
    for nm, r in rows_summary:
        m, macro = r["metrics"], r["macro_domain"]
        print(f"{nm:<14} {m['MAP']*100:>6.2f} {m['R@1']*100:>6.2f} "
              f"{m['R@10']*100:>6.2f} {m['R@20']*100:>6.2f} "
              f"{macro['R@10']*100:>10.2f}")
    print("=" * 96)
    print("* SkillDOC row quoted from the canonical run for reference.")

    if not args.no_registry and not args.smoke:
        update_registry(
            cfg["output"],
            config={"dataset": name, "seed": args.seed,
                    "k_grid": k_grid, "r_grid": r_grid,
                    "fit_ons": fit_ons, "top_k": args.top_k},
            experiment_name=f"M7 CBIE baseline — "
                            f"{'SkillRet' if name == 'skillret' else 'SRA-Bench'}",
            n_per_query=len(per_query.get("CBIE", [])))
    return output


def main():
    parser = argparse.ArgumentParser(
        description="M7 CBIE baseline (canonical protocol)")
    parser.add_argument("--dataset", choices=list(DATASETS) + ["all"],
                        default="all")
    parser.add_argument("--seed", type=int, default=SEED)
    parser.add_argument("--top-k", type=int, default=TOPK)
    parser.add_argument("--smoke", action="store_true",
                        help="tiny grids for a quick pipeline check")
    parser.add_argument("--no-registry", action="store_true",
                        help="do not update results/run_registry.json")
    args = parser.parse_args()

    names = list(DATASETS) if args.dataset == "all" else [args.dataset]
    for name in names:
        run_dataset(name, DATASETS[name], args)


if __name__ == "__main__":
    main()
