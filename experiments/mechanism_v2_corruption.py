#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""机制实验 v2（canonical 协议）：伪匹配破坏完整套件。

覆盖审稿要求：
  [1] canonical split：SRA 3240/1080/1080（test=1080），SkillRet 2636/879/877；
  [3] 每个 run 保存逐查询指标 NPZ（R@1/10/50、AP、RR@10、nDCG@10、
      n_gold、domain_id、query_id、test_pos）；
  [4] 同协议基线：Raw / Centering（与 ρ=0、ρ=1 完全相同 split 与 test 集合）；
  [5] global random matching 对照（在全部 train 配对池内置换，破坏区域结构，
      保持全局多重集）；
  [8] common-rank 检索（R∈{1,2,3,5}: pseudo / permuted(ρ=1) / gold）；
  [9] 聚类 seed 端点验证（ρ∈{0,1} × cluster seed∈{42,0,1,2,7}）。

冻结项：encoder、canonical split、skill 全局均值 centering、K-Means（train 拟合，
seed=42）、方法秩 R（SRA=2 / SkillRet=5）、top-k=50。
RNG（与 meta.json 一致）：每个 run 独立 default_rng(977 + 101*perm_seed + 100*rho_pct)。

断点续跑：默认跳过「JSON 可解析 + NPZ 键齐全 + 长度/查询顺序校验通过」的 run；
--force 强制全部重算。日志写入 results/mechanism_v2/{ds}_corruption.log。

用法：
  python3 -m experiments.mechanism_v2_corruption --dataset sra
  python3 -m experiments.mechanism_v2_corruption --dataset skillret
  python3 -m experiments.mechanism_v2_corruption --dataset sra --force
"""
import argparse
import hashlib
import importlib.util
import json
import os
import sys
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
RHOS = [0.0, 0.25, 0.50, 0.75, 1.00]
SEEDS = [0, 1, 2, 3, 4]
RANKS = [1, 2, 3, 5]
CSEEDS = [42, 0, 1, 2, 7]
TOPK = 50
MAX_EV = 10  # spectrum 脚本用；此处仅为 meta 记录
PERQ_KEYS = ["recall_at_1", "recall_at_10", "recall_at_50",
             "average_precision", "reciprocal_rank_at_10", "ndcg_at_10"]
METRIC_OF = {"R@1": "recall_at_1", "R@10": "recall_at_10", "R@50": "recall_at_50",
             "MAP": "average_precision", "MRR@10": "reciprocal_rank_at_10",
             "nDCG@10": "ndcg_at_10"}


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
    """同时写 stdout 与日志文件。"""

    def __init__(self, path):
        self.f = open(path, "w", encoding="utf-8")

    def __call__(self, msg=""):
        print(msg, flush=True)
        self.f.write(msg + "\n")
        self.f.flush()


def top_r_basis(residuals, rank):
    """残差协方差 top-rank 特征向量（列）。"""
    cov = residuals.T @ residuals / len(residuals)
    eigvals, eigvecs = np.linalg.eigh(cov)
    idx = np.argsort(eigvals)[::-1][:rank]
    return eigvecs[:, idx], eigvals[idx], eigvals


def permute_within(pairs, rho, rng):
    """簇内置换（保持多重集）：先选 m 个位置，再整体置换这些位置。"""
    n = len(pairs)
    m = int(round(rho * n))
    new = pairs.copy()
    if m <= 1 or rho <= 0:
        return new, 0.0
    pos = rng.choice(n, m, replace=False)
    perm = rng.permutation(m)
    new[pos] = pairs[pos][perm]
    changed = float((new != pairs).sum()) / n
    return new, changed


class Experiment:
    def __init__(self, ds, log):
        self.ds = ds
        self.log = log
        self.cfg = CONFIGS[ds]
        self.cp = load_cp()

        emb_dir = self.cfg["emb"] if os.path.isabs(self.cfg["emb"]) \
            else os.path.join(REPO, self.cfg["emb"])
        split_path = self.cfg["split"]
        if not os.path.exists(split_path):
            raise FileNotFoundError(f"canonical split 不存在: {split_path}")

        self.skill_emb, self.query_emb, self.skill_ids, self.query_meta = \
            self.cp.load_embeddings(emb_dir)
        self.query_ids = self.cp._query_ids(self.query_meta)
        self.split = self.cp.make_query_split(
            len(self.query_emb), 0.5, 42, split_path=split_path,
            query_ids=self.query_ids)
        self.train_idx, self.test_idx = self.split["train"], self.split["test"]

        # centering（skill 全局均值）
        self.skill_work, self.query_work, self.mu_s = self.cp.apply_centering(
            self.skill_emb, self.query_emb, return_mean=True)
        self.skill_f64 = np.asarray(self.skill_work, dtype=np.float64)
        self.query_f64 = np.asarray(self.query_work, dtype=np.float64)

        self.sid2row = {str(s): i for i, s in enumerate(self.skill_ids)}
        self.gold_sets = [set(str(g) for g in (m.get("skill_annotations") or []))
                          for m in self.query_meta]
        self.gold_rows = [set(self.sid2row[g] for g in gs if g in self.sid2row)
                          for gs in self.gold_sets]
        self.ds_labels = [m.get("dataset", "UNKNOWN") for m in self.query_meta]

        # 固定聚类（seed=42，仅 train 拟合）
        self.K, self.R = self.cfg["K"], self.cfg["R"]
        self.labels42 = self.fit_clusters(42)
        self.log(f"[{ds}] canonical: train={len(self.train_idx)} "
                 f"dev={len(self.split['dev'])} test={len(self.test_idx)} "
                 f"K={self.K} R={self.R}")

        self.clusters42 = self.build_clusters(self.labels42)

        self.out_dir = os.path.join(OUT_BASE, ds, "corruption")
        os.makedirs(self.out_dir, exist_ok=True)

        self.split_sha = sha256_file(split_path)
        self.emb_sha = {
            "skill_embeddings_sha256": sha256_file(
                os.path.join(emb_dir, "skill_embeddings.npy")),
            "query_embeddings_sha256": sha256_file(
                os.path.join(emb_dir, "query_embeddings.npy")),
        }

        # test 集逐查询元数据（所有 run 共享同一顺序）
        self.test_qids = [self.query_ids[i] for i in self.test_idx]
        self.test_gold = [self.gold_rows[i] for i in self.test_idx]
        self.test_ds = [self.ds_labels[i] for i in self.test_idx]
        self.eval_mask = [bool(g) for g in self.test_gold]
        self.n_eval = int(sum(self.eval_mask))
        self.test_pos = np.arange(len(self.test_idx), dtype=np.int32)
        self.n_gold_arr = np.array([len(g) for g in self.test_gold],
                                   dtype=np.int16)

        self.runs_generated, self.runs_reused = [], []
        self.protocol_tpl = dict(
            split_path=split_path, split_sha256=self.split_sha,
            skill_embeddings_sha256=self.emb_sha["skill_embeddings_sha256"],
            query_embeddings_sha256=self.emb_sha["query_embeddings_sha256"],
            K=self.K, topk_eval=TOPK,
            corruption_rng="default_rng(977 + 101*perm_seed + 100*rho_pct)",
            bootstrap=dict(n_boot=10000, seed=42, alpha=0.05),
            script_sha256=self_sha256())

    # ---------- 聚类 / cluster 缓存 ----------
    def fit_clusters(self, seed):
        labels, _ = self.cp.fit_query_clusters(
            self.query_work, self.train_idx, self.K, seed)
        return labels

    def build_clusters(self, labels):
        clusters = []
        for c in range(self.K):
            rows = self.train_idx[labels[self.train_idx] == c]
            if len(rows) == 0:
                continue
            q = self.query_f64[rows]
            pseudo = self.cp.retrieve_topk(q, self.skill_f64, 1)[:, 0]
            gold_res = []
            for r, row in enumerate(rows):
                for g in self.gold_rows[row]:
                    gold_res.append(q[r] - self.skill_f64[g])
            clusters.append(dict(c=c, rows=rows, q=q, pseudo=pseudo,
                                 gold_res=gold_res, n=len(rows),
                                 _vgold={}))
        return clusters

    def v_gold(self, cl, rank):
        if rank not in cl["_vgold"]:
            n = len(cl["gold_res"])
            cl["_vgold"][rank] = (top_r_basis(np.asarray(cl["gold_res"]), rank)[0]
                                  if n >= rank + 1 else None)
        return cl["_vgold"][rank]

    # ---------- 校准与检索 ----------
    def fit_directions(self, clusters, pairs_map, rank):
        """per-cluster 残差 PCA → union SVD 正交化（与主 pipeline 一致的容差）。"""
        dirs, used = [], 0
        for cl in clusters:
            res = cl["q"] - self.skill_f64[pairs_map[cl["c"]]]
            if len(res) < rank + 1:
                continue
            Vc, _, _ = top_r_basis(res, rank)
            dirs.append(Vc)
            used += 1
        if not dirs:
            raise ValueError("没有 cluster 满足拟合条件")
        v_all = np.hstack(dirs)
        u, sv, _ = np.linalg.svd(v_all, full_matrices=False)
        rel = np.finfo(np.float32).eps * max(v_all.shape) * (
            sv[0] if len(sv) else 0.0)
        v_ortho = u[:, sv > max(rel, 1e-7)].astype(np.float32)
        return v_ortho, used

    def mechanism(self, clusters, pairs_map, rank):
        """机制指标：与 gold-anchor 子空间的 overlap / principal angle / 能量占比。"""
        per_cluster, n_tot = [], 0
        for cl in clusters:
            vg = self.v_gold(cl, rank)
            if vg is None:
                continue
            res = cl["q"] - self.skill_f64[pairs_map[cl["c"]]]
            vc, top_vals, all_vals = top_r_basis(res, rank)
            svals = np.linalg.svd(vc.T @ vg, compute_uv=False)
            overlap = float((svals ** 2).sum() / rank)
            angle = float(np.degrees(np.arccos(np.clip(svals, -1, 1))).mean())
            energy = float(top_vals.sum() /
                           max(np.trace(res.T @ res / len(res)), 1e-12))
            per_cluster.append(dict(c=cl["c"], n=cl["n"],
                                    overlap=round(overlap, 4),
                                    angle_deg=round(angle, 4),
                                    energy_ratio=round(energy, 4)))
            n_tot += cl["n"]
        if not per_cluster:
            return None, None
        w = lambda key: float(np.average([m[key] for m in per_cluster],
                                         weights=[m["n"] for m in per_cluster]))
        return (dict(overlap=round(w("overlap"), 4),
                     angle_deg=round(w("angle_deg"), 4),
                     energy_ratio=round(w("energy_ratio"), 4)),
                [dict(m, n=int(m["n"])) for m in per_cluster])

    def eval_rankings(self, rankings):
        """逐查询指标（与 calibration_pipeline 单查询实现一致）+ 汇总。"""
        cp = self.cp
        arrays = {k: [] for k in PERQ_KEYS}
        domains = []
        for qi, ranked in enumerate(rankings):
            gold = self.test_gold[qi]
            if not gold:  # 无金标查询不参与指标
                continue
            m = cp._compute_single_query_metrics(
                np.asarray(ranked), gold, len(gold), rankings.shape[1])
            for met, key in METRIC_OF.items():
                arrays[key].append(float(m[met]))
            domains.append(self.test_ds[qi])
        arrs = {k: np.asarray(v, dtype=np.float32) for k, v in arrays.items()}
        metrics = {met: round(float(arrs[key].mean()), 4)
                   for met, key in METRIC_OF.items()}
        # macro-domain R@10
        dom = np.array(domains)
        metrics["macro_R@10"] = round(float(np.mean(
            [arrs["recall_at_10"][dom == d].mean() for d in sorted(set(dom))])), 4)
        return metrics, arrs

    # ---------- run 落盘 / 续跑 ----------
    def run_exists(self, run_key):
        jp = os.path.join(self.out_dir, f"{run_key}.json")
        np_ = os.path.join(self.out_dir, f"{run_key}_perq.npz")
        if not (os.path.exists(jp) and os.path.exists(np_)):
            return None
        try:
            with open(jp) as f:
                payload = json.load(f)
            if "protocol" not in payload or "perq_file" not in payload:
                return None
            with np.load(np_, allow_pickle=False) as z:
                if not set(PERQ_KEYS) <= set(z.files):
                    return None
                if len(z["recall_at_10"]) != self.n_eval:
                    return None
                # 查询顺序校验：所有 run 必须使用完全相同的 test 顺序
                saved_qids = z["query_id"].tolist()
                expect = [q for q, ok in zip(self.test_qids, self.eval_mask) if ok]
                if saved_qids != expect:
                    return None
            return payload
        except Exception:
            return None

    def save_run(self, run_key, payload, arrs):
        arrs = dict(arrs)
        arrs["n_gold"] = self.n_gold_arr[self.eval_mask] \
            if isinstance(self.eval_mask, list) else self.n_gold_arr[self.eval_mask]
        arrs["domain_id"] = np.array(
            [d for d, ok in zip(self.test_ds, self.eval_mask) if ok])
        arrs["query_id"] = np.array(
            [q for q, ok in zip(self.test_qids, self.eval_mask) if ok])
        arrs["test_pos"] = self.test_pos[np.asarray(self.eval_mask)]
        np.savez_compressed(os.path.join(self.out_dir, f"{run_key}_perq.npz"),
                            **arrs)
        payload["perq_file"] = f"{run_key}_perq.npz"
        with open(os.path.join(self.out_dir, f"{run_key}.json"), "w") as f:
            json.dump(payload, f, ensure_ascii=False, indent=1)

    def _base_payload(self, **kw):
        p = dict(dataset=self.ds)
        p.update(kw)
        return p

    def calib_run(self, run_key, clusters, pairs_map, rank, extra,
                  mechanism=True, force=False):
        """完整链路：拟合方向 → 投影 → 检索 → 逐查询指标 → 落盘。"""
        if not force:
            cached = self.run_exists(run_key)
            if cached is not None:
                self.runs_reused.append(run_key)
                return cached
        v_ortho, used = self.fit_directions(clusters, pairs_map, rank)
        sk_p = self.cp.apply_low_rank_projection(self.skill_f64, v_ortho)
        q_p = self.cp.apply_low_rank_projection(
            self.query_f64[self.test_idx], v_ortho)
        rankings = self.cp.retrieve_topk(q_p, sk_p, TOPK)
        metrics, arrs = self.eval_rankings(rankings)
        mech_w = mech_c = None
        if mechanism:
            mech_w, mech_c = self.mechanism(clusters, pairs_map, rank)
        payload = self._base_payload(R=rank, n_clusters_used=used,
                                     n_directions=int(v_ortho.shape[1]),
                                     metrics=metrics, **extra)
        if mech_w is not None:
            payload["mechanism_weighted"] = mech_w
            payload["mechanism_per_cluster"] = mech_c
        payload["n_test_queries"] = int(len(self.test_idx))
        payload["n_eval_queries"] = int(self.n_eval)
        payload["protocol"] = dict(self.protocol_tpl)
        self.save_run(run_key, payload, arrs)
        self.runs_generated.append(run_key)
        return payload

    def plain_run(self, run_key, skill_mat, query_mat, extra, force=False):
        """无投影基线（raw / centering）。"""
        if not force:
            cached = self.run_exists(run_key)
            if cached is not None:
                self.runs_reused.append(run_key)
                return cached
        rankings = self.cp.retrieve_topk(query_mat, skill_mat, TOPK)
        metrics, arrs = self.eval_rankings(rankings)
        payload = self._base_payload(R=0, n_directions=0, metrics=metrics, **extra)
        payload["n_test_queries"] = int(len(self.test_idx))
        payload["n_eval_queries"] = int(self.n_eval)
        payload["protocol"] = dict(self.protocol_tpl)
        self.save_run(run_key, payload, arrs)
        self.runs_generated.append(run_key)
        return payload

    # ---------- 各条件 ----------
    def pairs_within(self, clusters, rho, seed):
        rng = np.random.default_rng(977 + 101 * seed + 100 * int(rho * 100))
        pairs, changed_w, n_tot = {}, 0.0, 0
        for cl in clusters:
            new, changed = permute_within(cl["pseudo"], rho, rng)
            pairs[cl["c"]] = new
            changed_w += changed * cl["n"]
            n_tot += cl["n"]
        return pairs, changed_w / n_tot

    def pairs_global(self, clusters, rho, seed):
        """全局池置换：保持全局多重集，破坏 cluster 区域对应。"""
        rng = np.random.default_rng(977 + 101 * seed + 100 * int(rho * 100))
        sizes = [cl["n"] for cl in clusters]
        pooled = np.concatenate([cl["pseudo"] for cl in clusters])
        orig = pooled.copy()
        N = len(pooled)
        m = int(round(rho * N))
        if m >= 2:
            pos = rng.choice(N, m, replace=False)
            perm = rng.permutation(m)
            pooled[pos] = pooled[pos][perm]
        eff = float((pooled != orig).mean())
        pairs, off = {}, 0
        for cl, n in zip(clusters, sizes):
            pairs[cl["c"]] = pooled[off:off + n]
            off += n
        return pairs, eff

    def run_all(self, force=False):
        log = self.log
        R = self.R
        t0 = time.perf_counter()

        # ---- 预检：pseudo top-1 集中度 ----
        log("== 预检：pseudo top-1 集中度（每 cluster）==")
        precheck = []
        for cl in self.clusters42:
            uniq = np.unique(cl["pseudo"])
            mode = np.bincount(cl["pseudo"]).max()
            precheck.append(dict(
                c=cl["c"], n_train=int(cl["n"]),
                unique_pseudo=int(len(uniq)),
                unique_share=round(float(len(uniq) / cl["n"]), 4),
                mode_share=round(float(mode / cl["n"]), 4),
                gold_residual_samples=int(len(cl["gold_res"]))))
            log(f"  cluster {cl['c']}: train={cl['n']}, "
                f"unique={len(uniq)} ({len(uniq)/cl['n']*100:.0f}%), "
                f"众数={mode/cl['n']*100:.0f}%, gold样本={len(cl['gold_res'])}")
        with open(os.path.join(OUT_BASE, self.ds, "precheck.json"), "w") as f:
            json.dump(precheck, f, ensure_ascii=False, indent=1)

        def show(key, p, extra=""):
            m = p["metrics"]
            mech = p.get("mechanism_weighted")
            ms = (f" overlap={mech['overlap']:.3f} angle={mech['angle_deg']:.1f}°"
                  if mech else "")
            log(f"  [{time.perf_counter()-t0:7.1f}s] {key}: "
                f"R@10={m['R@10']:.4f} MAP={m['MAP']:.4f}{extra}{ms}")

        # ---- 同协议基线（requirement 4）----
        log("== 基线（同协议 Raw / Centering）==")
        p = self.plain_run("raw", self.skill_emb.astype(np.float32),
                           self.query_emb[self.test_idx].astype(np.float32),
                           dict(condition="raw", matching=None, rho=None,
                                seed=None, cluster_seed=None,
                                effective_change_rate=0.0), force)
        show("raw", p)
        p = self.plain_run("centering", self.skill_f64,
                           self.query_f64[self.test_idx],
                           dict(condition="centering", matching=None, rho=None,
                                seed=None, cluster_seed=None,
                                effective_change_rate=0.0), force)
        show("centering", p)

        # ---- within-cluster 破坏扫描（requirement 1/3/4）----
        log("== within-cluster 破坏扫描 ==")
        for rho in RHOS:
            seeds = [0] if rho == 0.0 else SEEDS
            for s in seeds:
                key = f"within_rho{int(rho*100):03d}_seed{s}"
                pairs, eff = self.pairs_within(self.clusters42, rho, s)
                p = self.calib_run(
                    key, self.clusters42, pairs, R,
                    dict(condition="within", matching="within", rho=rho, seed=s,
                         cluster_seed=42,
                         effective_change_rate=round(eff, 4)), force=force)
                show(key, p, f" eff_chg={eff:.4f}")

        # ---- global random matching（requirement 5）----
        log("== global random matching 扫描 ==")
        for rho in RHOS[1:]:
            for s in SEEDS:
                key = f"global_rho{int(rho*100):03d}_seed{s}"
                pairs, eff = self.pairs_global(self.clusters42, rho, s)
                p = self.calib_run(
                    key, self.clusters42, pairs, R,
                    dict(condition="global", matching="global", rho=rho, seed=s,
                         cluster_seed=42,
                         effective_change_rate=round(eff, 4)), force=force)
                show(key, p, f" eff_chg={eff:.4f}")

        # ---- common-rank（requirement 8）----
        log(f"== common-rank（R∈{RANKS}: pseudo / permuted(ρ=1) / gold）==")
        for r in RANKS:
            pairs0 = {cl["c"]: cl["pseudo"] for cl in self.clusters42}
            p = self.calib_run(
                f"rank{r}_pseudo", self.clusters42, pairs0, r,
                dict(condition="pseudo", matching=None, rho=0.0, seed=0,
                     cluster_seed=42, effective_change_rate=0.0), force=force)
            show(f"rank{r}_pseudo", p)
            for s in SEEDS:
                pairs, eff = self.pairs_within(self.clusters42, 1.0, s)
                p = self.calib_run(
                    f"rank{r}_perm_seed{s}", self.clusters42, pairs, r,
                    dict(condition="perm", matching=None, rho=1.0, seed=s,
                         cluster_seed=42,
                         effective_change_rate=round(eff, 4)), force=force)
                show(f"rank{r}_perm_seed{s}", p, f" eff_chg={eff:.4f}")
            # gold-anchor 方向（train 金标残差，无泄漏）
            gold_pairs, used = [], 0
            dirs = []
            for cl in self.clusters42:
                if len(cl["gold_res"]) < r + 1:
                    continue
                Vc, _, _ = top_r_basis(np.asarray(cl["gold_res"]), r)
                dirs.append(Vc)
                used += 1
            if dirs:
                v_all = np.hstack(dirs)
                u, sv, _ = np.linalg.svd(v_all, full_matrices=False)
                rel = np.finfo(np.float32).eps * max(v_all.shape) * sv[0]
                v_ortho = u[:, sv > max(rel, 1e-7)].astype(np.float32)
                if not force and self.run_exists(f"rank{r}_gold") is not None:
                    self.runs_reused.append(f"rank{r}_gold")
                else:
                    sk_p = self.cp.apply_low_rank_projection(self.skill_f64, v_ortho)
                    q_p = self.cp.apply_low_rank_projection(
                        self.query_f64[self.test_idx], v_ortho)
                    rankings = self.cp.retrieve_topk(q_p, sk_p, TOPK)
                    metrics, arrs = self.eval_rankings(rankings)
                    payload = self._base_payload(
                        condition="gold", matching=None, rho=None, seed=None,
                        cluster_seed=42, R=r, n_clusters_used=used,
                        n_directions=int(v_ortho.shape[1]),
                        effective_change_rate=0.0, metrics=metrics)
                    payload["n_test_queries"] = int(len(self.test_idx))
                    payload["n_eval_queries"] = int(self.n_eval)
                    payload["protocol"] = dict(self.protocol_tpl)
                    self.save_run(f"rank{r}_gold", payload, arrs)
                    self.runs_generated.append(f"rank{r}_gold")
                show(f"rank{r}_gold",
                     json.load(open(os.path.join(
                         self.out_dir, f"rank{r}_gold.json"))))

        # ---- 聚类 seed 端点验证（requirement 9）----
        log(f"== 聚类 seed 端点验证（ρ∈{{0,1}} × cluster seed{CSEEDS}）==")
        for cs in CSEEDS:
            clusters = self.clusters42 if cs == 42 else self.build_clusters(
                self.fit_clusters(cs))
            pairs0 = {cl["c"]: cl["pseudo"] for cl in clusters}
            p = self.calib_run(
                f"cseed{cs}_rho000_seed0", clusters, pairs0, R,
                dict(condition="within", matching="pseudo", rho=0.0, seed=0,
                     cluster_seed=cs, effective_change_rate=0.0), force=force)
            show(f"cseed{cs}_rho000_seed0", p)
            for s in SEEDS:
                pairs, eff = self.pairs_within(clusters, 1.0, s)
                p = self.calib_run(
                    f"cseed{cs}_rho100_seed{s}", clusters, pairs, R,
                    dict(condition="within", matching="within", rho=1.0,
                         seed=s, cluster_seed=cs,
                         effective_change_rate=round(eff, 4)), force=force)
                show(f"cseed{cs}_rho100_seed{s}", p, f" eff_chg={eff:.4f}")

        self.write_meta()
        log(f"[{self.ds}] corruption 阶段完成，输出目录: {self.out_dir}")
        log(f"  生成 {len(self.runs_generated)} 个 run，"
            f"复用 {len(self.runs_reused)} 个已有 run"
            + ("（--force 重算全部）" if force else ""))

    def write_meta(self):
        meta = dict(
            dataset=self.ds,
            generated_at=datetime.now(timezone(timedelta(hours=8))).isoformat(),
            split=dict(
                path=self.cfg["split"], sha256=self.split_sha,
                n_train=int(len(self.train_idx)),
                n_dev=int(len(self.split["dev"])),
                n_test=int(len(self.test_idx)),
                note="canonical split（与 Table 1 同协议）；dev 未用于机制实验（超参已锁定）"),
            embeddings=dict(
                dir=(self.cfg["emb"] if os.path.isabs(self.cfg["emb"])
                     else os.path.join(REPO, self.cfg["emb"])),
                **self.emb_sha,
                skill_shape=list(self.skill_emb.shape),
                query_shape=list(self.query_emb.shape)),
            method=dict(K=self.K, R=self.R,
                        centering="skill-global-mean（主 pipeline apply_centering）",
                        topk_eval=TOPK,
                        retrieval="cosine（L2 归一化内积），与主 pipeline retrieve_topk 一致"),
            seeds=dict(
                corruption_perm=SEEDS,
                corruption_rng="default_rng(977 + 101*perm_seed + 100*rho_pct)",
                clustering=42, clustering_endpoint=CSEEDS,
                spectrum_perm=1000,
                spectrum_rng="default_rng(4242 + cluster_id)",
                bootstrap=dict(n_boot=10000, seed=42, alpha=0.05)),
            stats_conventions=dict(
                std_ddof=1, perm_null_std_ddof=1,
                empirical_p="p = (1 + #(T_b >= T_obs)) / (B + 1)",
                dataset_level_stat=("T_b = sum_c n_c * T_{b,c} / sum_c n_c"
                                    "（n_c = cluster train size）"),
                curve_ci=("每 seed 对 ρ=0 基线做 paired percentile bootstrap "
                          "(n_boot=10000, seed=42)；主口径为 seed 均值数组的 "
                          "paired bootstrap CI，跨 seed CI 并集另报")),
            git_commit=None,
            script_sha256=self_sha256(),
            run_inventory=dict(generated=self.runs_generated,
                               reused=self.runs_reused),
            output_layout=dict(
                corruption="corruption/{run_key}.json + {run_key}_perq.npz",
                spectrum="spectrum/spectrum_null_raw.npz + spectrum/spectrum_null.json",
                summary="corruption/corruption_summary.json + corruption/figure_data.csv + ../summary.md"))
        with open(os.path.join(OUT_BASE, self.ds, "meta.json"), "w") as f:
            json.dump(meta, f, ensure_ascii=False, indent=1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", choices=list(CONFIGS), required=True)
    ap.add_argument("--force", action="store_true",
                    help="忽略已有 run，全部重算（默认断点续跑）")
    args = ap.parse_args()
    os.makedirs(os.path.join(OUT_BASE, args.dataset), exist_ok=True)
    log = Tee(os.path.join(OUT_BASE, f"{args.dataset}_corruption.log"))
    exp = Experiment(args.dataset, log)
    exp.run_all(force=args.force)


if __name__ == "__main__":
    main()
