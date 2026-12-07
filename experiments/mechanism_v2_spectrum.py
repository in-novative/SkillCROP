#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""机制实验 v2（canonical 协议）：残差谱随机零假设。

覆盖审稿要求：
  [2] 保存 1000 次置换的原始谱统计数组（spectrum_null_raw.npz）：
      E1/ER/E_top2/GR_null [n_perm, K]、cluster_size [K]、对应 real [K]、
      以及逐方向能量 eigen_energy_null [n_perm, K, max_ev] /
      eigen_energy_real [K, max_ev]；dataset-level 统计量按
      T_b = Σ_c n_c·T_{b,c} / Σ_c n_c 逐置换计算，构成真正的
      dataset-level null distribution；经验 p 使用加一修正
      p = (1 + #(T_b ≥ T_obs)) / (B + 1)（B=1000 时最小 p = 1/1001 ≈ 0.000999）；
  [7] 统一 rank 谱比较：E1/E2/E3/E5 与逐方向能量 e_j = λ_j / Σλ，
      null 逐维保存，跨数据集可比（SRA R=2 vs SkillRet R=5）。

冻结项：canonical split、centering、K-Means（train 拟合，seed=42）、方法秩 R。
RNG：每 cluster 独立 default_rng(4242 + cluster_id)（与 meta.json 一致）。

断点续跑：spectrum_null_raw.npz 存在且 n_perm 一致 → 复用原始数组、仅重建
JSON；--force 重算置换。日志写入 results/mechanism_v2/{ds}_spectrum.log。

用法：
  python3 -m experiments.mechanism_v2_spectrum --dataset sra
  python3 -m experiments.mechanism_v2_spectrum --dataset skillret --n-perm 1000
"""
import argparse
import hashlib
import importlib.util
import json
import os
import time
from datetime import datetime, timezone, timedelta

import numpy as np

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT_BASE = os.path.join(REPO, "results", "mechanism_v2")

CONFIGS = {
    "sra": dict(emb="embeddings_sra",
                split="splits/sra_canonical.json", K=6, R=2),
    "skillret": dict(emb="embeddings_skillret",
                     split="splits/skillret_canonical.json",
                     K=6, R=5),
}
N_PERM_DEFAULT = 1000
MAX_EV = 10          # 每方向能量最多保存前 10 维
UNIFIED_RANKS = [1, 2, 3, 5]  # 跨数据集统一口径（requirement 7）


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def self_sha256():
    return sha256_file(os.path.abspath(__file__))


def load_cp():
    spec = importlib.util.spec_from_file_location(
        "calibration_pipeline", os.path.join(REPO, "calibration_pipeline.py"))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


class Tee:
    def __init__(self, path):
        self.f = open(path, "w", encoding="utf-8")

    def __call__(self, msg=""):
        print(msg, flush=True)
        self.f.write(msg + "\n")
        self.f.flush()


def spectrum_eigs(residuals):
    """残差协方差特征值（降序）。"""
    cov = residuals.T @ residuals / len(residuals)
    return np.sort(np.linalg.eigvalsh(cov))[::-1]


def spec_stats_from_eigs(eig, R):
    total = max(eig.sum(), 1e-12)
    return dict(
        E1=float(eig[0] / total),
        ER=float(eig[:R].sum() / total),
        E_top2=float(eig[:2].sum() / total),
        GR=float(eig[R - 1] / max(eig[R], 1e-12)))


def ds_level_stat(null_byc, real, weights, R, stats):
    """dataset-level：按 cluster train 样本数加权。

    null_byc: {metric: [K][B]}；返回逐指标 dict（real/null 分布/p 值等）。
    """
    out = {}
    for met in stats:
        arr_bk = np.asarray(null_byc[met])            # [B, K]
        T_null = arr_bk @ (weights / weights.sum())   # 加权到 dataset-level
        obs = float(np.dot(weights, np.asarray(real[met])) / weights.sum())
        mean = float(T_null.mean())
        std = float(T_null.std(ddof=1))
        lo, hi = np.quantile(T_null, [0.025, 0.975])
        out[met] = dict(
            real=round(obs, 6),
            null_mean=round(mean, 6),
            null_std_ddof1=round(std, 6),
            null_ci95=[round(float(lo), 6), round(float(hi), 6)],
            obs_minus_null=round(obs - mean, 6),
            empirical_percentile=round(float((T_null <= obs).mean()) * 100, 2),
            empirical_p_plus_one=round(
                float((1 + (T_null >= obs).sum()) / (len(T_null) + 1)), 6),
            standardized=round(float((obs - mean) / max(std, 1e-12)), 3))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", choices=list(CONFIGS), required=True)
    ap.add_argument("--n-perm", type=int, default=N_PERM_DEFAULT)
    ap.add_argument("--force", action="store_true",
                    help="重算置换（默认复用已有 spectrum_null_raw.npz）")
    args = ap.parse_args()
    cfg = CONFIGS[args.dataset]
    ds = args.dataset
    cp = load_cp()
    os.makedirs(os.path.join(OUT_BASE, ds, "spectrum"), exist_ok=True)
    log = Tee(os.path.join(OUT_BASE, f"{ds}_spectrum.log"))
    raw_path = os.path.join(OUT_BASE, ds, "spectrum", "spectrum_null_raw.npz")
    json_path = os.path.join(OUT_BASE, ds, "spectrum", "spectrum_null.json")

    K, R, B, MAXE = cfg["K"], cfg["R"], args.n_perm, MAX_EV
    reused = False
    if not args.force and os.path.exists(raw_path):
        try:
            with np.load(raw_path, allow_pickle=False) as z:
                if int(z["n_perm"]) == B and int(z["method_rank"]) == R \
                        and z["E1_null"].shape[1] == K:
                    arrays = {k: z[k] for k in z.files}
                    reused = True
        except Exception:
            reused = False

    if reused:
        log(f"[{ds}] 复用已有原始数组 {raw_path}（n_perm={B}），仅重建 JSON")
    else:
        emb_dir = cfg["emb"] if os.path.isabs(cfg["emb"]) \
            else os.path.join(REPO, cfg["emb"])
        skill_emb, query_emb, skill_ids, query_meta = cp.load_embeddings(emb_dir)
        query_ids = cp._query_ids(query_meta)
        split = cp.make_query_split(len(query_emb), 0.5, 42,
                                    split_path=cfg["split"],
                                    query_ids=query_ids)
        train_idx = split["train"]
        skill_work, query_work, _ = cp.apply_centering(
            skill_emb, query_emb, return_mean=True)
        skill_f64 = np.asarray(skill_work, dtype=np.float64)
        query_f64 = np.asarray(query_work, dtype=np.float64)
        labels, _ = cp.fit_query_clusters(query_work, train_idx, K, 42)
        log(f"[{ds}] canonical: train={len(train_idx)} K={K} R={R} "
            f"置换次数={B}")

        clusters = []
        for c in range(K):
            rows = train_idx[labels[train_idx] == c]
            if len(rows) < R + 2 or len(rows) < MAXE + 1:
                log(f"  cluster {c}: train={len(rows)} 样本不足，跳过")
                continue
            clusters.append((c, rows, query_f64[rows]))
        Ke = len(clusters)

        E1_n = np.zeros((B, Ke)); ER_n = np.zeros((B, Ke))
        E2_n = np.zeros((B, Ke)); GR_n = np.zeros((B, Ke))
        ee_n = np.zeros((B, Ke, MAXE))
        E1_r = np.zeros(Ke); ER_r = np.zeros(Ke)
        E2_r = np.zeros(Ke); GR_r = np.zeros(Ke)
        ee_r = np.zeros((Ke, MAXE))
        sizes = np.zeros(Ke, dtype=np.int64)

        for i, (c, rows, q) in enumerate(clusters):
            t0 = time.perf_counter()
            pseudo = cp.retrieve_topk(q, skill_f64, 1)[:, 0]
            eig_real = spectrum_eigs(q - skill_f64[pseudo])
            E1_r[i], ER_r[i] = (eig_real[0] / eig_real.sum(),
                                eig_real[:R].sum() / eig_real.sum())
            E2_r[i] = eig_real[:2].sum() / eig_real.sum()
            GR_r[i] = eig_real[R - 1] / max(eig_real[R], 1e-12)
            ee_r[i] = eig_real[:MAXE] / eig_real.sum()
            rng = np.random.default_rng(4242 + c)
            for b in range(B):
                eig = spectrum_eigs(q - skill_f64[
                    pseudo[rng.permutation(len(pseudo))]])
                total = eig.sum()
                E1_n[b, i] = eig[0] / total
                ER_n[b, i] = eig[:R].sum() / total
                E2_n[b, i] = eig[:2].sum() / total
                GR_n[b, i] = eig[R - 1] / max(eig[R], 1e-12)
                ee_n[b, i] = eig[:MAXE] / total
            sizes[i] = len(rows)
            log(f"  cluster {c} (n={len(rows)}): E1 real={E1_r[i]:.3f} "
                f"null_mean={E1_n[:, i].mean():.3f} "
                f"({time.perf_counter()-t0:.1f}s / {B} perms)")

        arrays = dict(E1_null=E1_n, ER_null=ER_n, E_top2_null=E2_n,
                      GR_null=GR_n, cluster_size=sizes,
                      E1_real=E1_r, ER_real=ER_r, E_top2_real=E2_r,
                      GR_real=GR_r, eigen_energy_null=ee_n,
                      eigen_energy_real=ee_r,
                      n_perm=np.int64(B), method_rank=np.int64(R),
                      max_ev=np.int64(MAXE))
        np.savez_compressed(raw_path, **arrays)
        log(f"原始数组已保存: {raw_path}")

    # ---- dataset-level 统计（加权 T_b；加一校正 p）----
    w = arrays["cluster_size"].astype(np.float64)
    stats4 = ["E1", f"ER(rank={R})", "E_top2", "GR"]
    null4 = {"E1": arrays["E1_null"], f"ER(rank={R})": arrays["ER_null"],
             "E_top2": arrays["E_top2_null"], "GR": arrays["GR_null"]}
    real4 = {"E1": arrays["E1_real"], f"ER(rank={R})": arrays["ER_real"],
             "E_top2": arrays["E_top2_real"], "GR": arrays["GR_real"]}
    dataset_level = ds_level_stat(null4, real4, w, R, stats4)

    # 统一 rank（E_k = 前 k 维累计能量占比）与逐方向能量（requirement 7）
    ee_n, ee_r = arrays["eigen_energy_null"], arrays["eigen_energy_real"]
    cum_n, cum_r = np.cumsum(ee_n, axis=2), np.cumsum(ee_r, axis=1)
    unified, per_dir = {}, {}
    for k in UNIFIED_RANKS:
        unified[f"E{k}"] = ds_level_stat(
            {f"E{k}": cum_n[:, :, k - 1]}, {f"E{k}": cum_r[:, k - 1]},
            w, R, [f"E{k}"])[f"E{k}"]
    for j in range(MAXE):
        per_dir[f"e{j+1}"] = ds_level_stat(
            {f"e{j+1}": ee_n[:, :, j]}, {f"e{j+1}": ee_r[:, j]},
            w, R, [f"e{j+1}"])[f"e{j+1}"]
    dataset_level["unified_rank"] = unified
    dataset_level["per_direction"] = per_dir

    # ---- per-cluster 摘要 ----
    per_cluster = []
    for i in range(len(w)):
        entry = {"c": int(i), "n_train": int(w[i]),
                 "real": {m: round(float(real4[m][i]), 4) for m in stats4}}
        for m in stats4:
            arr = null4[m][:, i]
            lo, hi = np.quantile(arr, [0.025, 0.975])
            entry[f"null_mean_{m.split('(')[0]}"] = round(float(arr.mean()), 4)
            entry[f"null_ci_{m.split('(')[0]}"] = [round(float(lo), 4),
                                                   round(float(hi), 4)]
            entry[f"percentile_{m.split('(')[0]}"] = round(
                float((arr <= real4[m][i]).mean()) * 100, 1)
            entry[f"z_{m.split('(')[0]}"] = round(
                float((real4[m][i] - arr.mean()) / max(arr.std(ddof=1), 1e-12)), 2)
        per_cluster.append(entry)

    out = dict(
        dataset=ds,
        generated_at=datetime.now(timezone(timedelta(hours=8))).isoformat(),
        source=os.path.relpath(raw_path, REPO),
        n_perm=int(arrays["n_perm"]),
        weights="n_c / sum(n_c)，n_c = cluster train size",
        empirical_p="p = (1 + #(T_b >= T_obs)) / (B + 1)",
        stats_conventions=["null_std_ddof=1", "CI=percentile 2.5/97.5",
                           "dataset-level T_b = sum_c n_c*T_{b,c} / sum_c n_c"],
        method_rank=R, script_sha256=self_sha256(),
        dataset_level=dataset_level, per_cluster=per_cluster)
    with open(json_path, "w") as f:
        json.dump(out, f, ensure_ascii=False, indent=1)
    log(f"dataset-level 零假设已保存: {json_path}")
    for m in stats4:
        s = dataset_level[m]
        log(f"  {m:<10}: real={s['real']:.4f} null={s['null_mean']:.4f} "
            f"Δ={s['obs_minus_null']:+.4f} p={s['empirical_p_plus_one']}")
    log("  统一 rank（累计能量）: " + " ".join(
        f"E{k}={unified[f'E{k}']['real']:.4f}(p={unified[f'E{k}']['empirical_p_plus_one']})"
        for k in UNIFIED_RANKS))
    log("  逐方向能量 real: " + " ".join(
        f"e{j+1}={per_dir[f'e{j+1}']['real']:.4f}" for j in range(5)))


if __name__ == "__main__":
    main()
