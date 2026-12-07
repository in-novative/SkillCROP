# -*- coding: utf-8 -*-
"""离线检索阶段：导出/加载嵌入 → 校准拟合（仅 train 划分）→ test 实例 top-K 缓存。

复用 calibration_pipeline.py 的函数；只在冻结 split 的 test 查询上产出注入用 top-K。
"""

import importlib.util
import json
import os
import subprocess
import sys
import time

import numpy as np

from .config import abs_path
from .data import load_corpus, load_instances

_EMB_FILES = ("skill_embeddings.npy", "query_embeddings.npy",
              "skill_ids.json", "query_meta.json")


def _load_calibration_module(repo_root: str):
    path = os.path.join(repo_root, "calibration_pipeline.py")
    spec = importlib.util.spec_from_file_location("calibration_pipeline", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _emb_ready(emb_dir: str) -> bool:
    return all(os.path.exists(os.path.join(emb_dir, f)) for f in _EMB_FILES)


def _auto_export(cfg: dict, emb_dir: str):
    """按配置调用 export_embeddings.py 生成嵌入。"""
    rcfg = cfg["retrieval"]
    args = rcfg.get("export_args", {})
    cmd = [sys.executable, os.path.join(cfg["_repo_root"], "scripts", "export_embeddings.py"),
           "--output-dir", emb_dir,
           "--corpus-path", abs_path(cfg, cfg["data"]["corpus_path"]),
           "--instances-dir", abs_path(cfg, cfg["data"]["instances_dir"])]
    if "devices" in args:
        cmd += ["--devices", str(args["devices"])]
    if "skill_max_seq_length" in args:
        cmd += ["--skill-max-seq-length", str(args["skill_max_seq_length"])]
    if "query_max_seq_length" in args:
        cmd += ["--query-max-seq-length", str(args["query_max_seq_length"])]
    if "encode_batch_size" in args:
        cmd += ["--encode-batch-size", str(args["encode_batch_size"])]
    if args.get("skip_token_analysis"):
        cmd += ["--skip-token-analysis"]
    print("自动导出嵌入：", " ".join(cmd))
    subprocess.run(cmd, check=True, cwd=cfg["_repo_root"])


def _make_synthetic_embeddings(cfg: dict, emb_dir: str):
    """冒烟用合成嵌入（金标向量+噪声），验证链路；不可用于正式实验。"""
    os.makedirs(emb_dir, exist_ok=True)
    rng = np.random.default_rng(0)
    corpus = load_corpus(cfg)
    instances = load_instances(cfg)
    d = 64
    skill_ids = [s["skill_id"] for s in corpus]
    skill_emb = rng.normal(size=(len(skill_ids), d)).astype(np.float32)
    skill_emb /= np.linalg.norm(skill_emb, axis=1, keepdims=True)
    sid_to_row = {sid: r for r, sid in enumerate(skill_ids)}
    q_rows, query_meta = [], []
    for inst in instances:
        gold = inst.get("skill_annotations") or []
        rows = [sid_to_row[g] for g in gold if g in sid_to_row]
        if rows:
            base = skill_emb[rows[0]] + 0.3 * rng.normal(size=d).astype(np.float32)
        else:
            base = rng.normal(size=d).astype(np.float32)
        q_rows.append(base / np.linalg.norm(base))
        query_meta.append({"query_id": inst["instance_id"],
                           "dataset": inst["dataset"],
                           "skill_annotations": gold})
    np.save(os.path.join(emb_dir, "skill_embeddings.npy"), skill_emb)
    np.save(os.path.join(emb_dir, "query_embeddings.npy"),
            np.asarray(q_rows, dtype=np.float32))
    with open(os.path.join(emb_dir, "skill_ids.json"), "w") as f:
        json.dump(skill_ids, f)
    with open(os.path.join(emb_dir, "query_meta.json"), "w") as f:
        json.dump(query_meta, f)
    print(f"合成嵌入已写入 {emb_dir}（仅冒烟，{len(query_meta)} 查询）")


def build(cfg: dict, smoke: bool = False) -> dict:
    """执行离线校准检索，产出 top-K 缓存 + artifact + 指标 + meta。"""
    rcfg = cfg["retrieval"]
    cp = _load_calibration_module(cfg["_repo_root"])
    run_dir = abs_path(cfg, cfg["run"]["dir"])
    os.makedirs(run_dir, exist_ok=True)
    emb_dir = abs_path(cfg, rcfg["emb_dir"])
    if smoke:
        emb_dir = os.path.join(abs_path(cfg, cfg["run"]["dir"]), "smoke_emb")
        if not _emb_ready(emb_dir):
            _make_synthetic_embeddings(cfg, emb_dir)
    elif not _emb_ready(emb_dir):
        if rcfg.get("auto_export"):
            _auto_export(cfg, emb_dir)
        else:
            raise FileNotFoundError(
                f"嵌入目录不完整：{emb_dir}\n"
                f"  方式一：运行 python scripts/export_embeddings.py --output-dir {emb_dir}\n"
                f"  方式二：配置 retrieval.auto_export: true 后重试")

    # 1. 加载嵌入与金标
    skill_emb, query_emb, skill_ids, query_meta = cp.load_embeddings(emb_dir)
    query_ids = cp._query_ids(query_meta)
    gold_index_sets, ds_labels, _ = cp.build_gold_sets(
        query_meta, skill_ids, return_stats=True)
    qid_to_row = {q: i for i, q in enumerate(query_ids)}

    # 2. 冻结 split（train 仅用于拟合；test 才是端到端评测集）
    manifest_path = abs_path(cfg, cfg["split"]["path"])
    split = cp.make_query_split(
        len(query_emb), float(cfg["split"]["train_ratio"]),
        int(cfg["split"]["seed"]), split_path=manifest_path,
        query_ids=query_ids)
    train_idx, test_idx = split["train"], split["test"]

    # 3. 中心化
    if rcfg.get("centering", True):
        skill_work, query_work, mu_s = cp.apply_centering(
            skill_emb, query_emb, return_mean=True)
    else:
        skill_work = skill_emb.copy()
        query_work = query_emb.copy()
        mu_s = np.zeros(skill_emb.shape[1], dtype=np.float32)

    # 4. K-Means（仅在 train 上拟合）
    n_clusters, proj_rank = int(rcfg["n_clusters"]), int(rcfg["proj_rank"])
    topk_export = int(rcfg["topk_export"])
    cluster_model = None
    if proj_rank > 0:
        cluster_labels, cluster_model = cp.fit_query_clusters(
            query_work, train_idx, n_clusters, int(cfg["split"]["seed"]))
    else:
        cluster_labels = np.zeros(len(query_emb), dtype=np.int64)

    # 5. 校准 + 检索（计时用于摊销检索延迟）
    t0 = time.perf_counter()
    test_rankings, test_rows, artifact = cp.calibrate_and_retrieve(
        skill_work, query_work, cluster_labels, n_clusters, proj_rank,
        topk_export,
        train_indices=train_idx, test_indices=test_idx,
        cluster_centers=(cluster_model.cluster_centers_
                         if cluster_model is not None else None),
        return_artifact=True)
    search_s = time.perf_counter() - t0

    # 6. top-K 缓存（按 instance_id）
    cache, hit_counts = {}, {k: 0 for k in (1, 3, 5) if k <= topk_export}
    n_gold_test = 0
    for row, ranking in zip(test_rows, test_rankings):
        qid = query_ids[row]
        topk_ids = [str(skill_ids[i]) for i in ranking[:topk_export]]
        gold = [g for g in (query_meta[row].get("skill_annotations") or [])]
        gold_set = set(gold)
        if gold_set:
            n_gold_test += 1
            for k in hit_counts:
                if gold_set & set(topk_ids[:k]):
                    hit_counts[k] += 1
        cache[qid] = {"topk": topk_ids, "gold": gold}

    # 7. 检索指标（诊断用）
    test_gold = [gold_index_sets[i] for i in test_rows]
    test_ds = [ds_labels[i] for i in test_rows]
    results = cp.evaluate_retrieval(
        test_rankings, test_gold, test_ds, include_macro_dataset=True)
    results = {ds: {m: float(v) for m, v in ms.items()}
               for ds, ms in results.items()}

    # 8. 落盘（smoke 产物与正式产物分开存放）
    suffix = "_smoke" if smoke else ""
    cache_path = os.path.join(run_dir, f"topk_cache{suffix}.json")
    with open(cache_path, "w", encoding="utf-8") as f:
        json.dump(cache, f, ensure_ascii=False)
    artifact["mu_s"] = np.asarray(mu_s, dtype=np.float32)
    artifact_path = os.path.join(run_dir, f"calib_artifact{suffix}.npz")
    cp.save_calibration_artifact(artifact, artifact_path)
    metrics_path = os.path.join(run_dir, f"retrieval_metrics{suffix}.json")
    with open(metrics_path, "w", encoding="utf-8") as f:
        json.dump(results, f, ensure_ascii=False, indent=1)
    meta = {
        "emb_dir": emb_dir, "smoke": bool(smoke),
        "n_skills": int(skill_emb.shape[0]),
        "n_queries": int(query_emb.shape[0]),
        "n_train": int(len(train_idx)), "n_test": int(len(test_idx)),
        "topk_export": topk_export,
        "centering": bool(rcfg.get("centering", True)),
        "n_clusters": n_clusters, "proj_rank": proj_rank,
        "fit_and_search_seconds": round(search_s, 3),
        "per_query_search_ms": round(search_s * 1000.0 / max(1, len(test_rows)), 3),
        "skill_hit_rate@k": {f"@{k}": round(hit_counts[k] / max(1, n_gold_test), 4)
                             for k in hit_counts},
    }
    meta_path = os.path.join(run_dir, f"retrieval_meta{suffix}.json")
    with open(meta_path, "w", encoding="utf-8") as f:
        json.dump(meta, f, ensure_ascii=False, indent=1)
    print(json.dumps(meta, ensure_ascii=False, indent=1))
    print(f"top-K 缓存 → {cache_path}\nartifact → {artifact_path}\n"
          f"检索指标 → {metrics_path}")
    return meta


def load_cache(cfg: dict, smoke: bool = False) -> tuple:
    suffix = "_smoke" if smoke else ""
    run_dir = abs_path(cfg, cfg["run"]["dir"])
    cache_path = os.path.join(run_dir, f"topk_cache{suffix}.json")
    meta_path = os.path.join(run_dir, f"retrieval_meta{suffix}.json")
    if not os.path.exists(cache_path):
        raise FileNotFoundError(
            f"top-K 缓存不存在：{cache_path}。"
            f"请先运行 python -m e2e_eval.pipeline build-retrieval"
            + (" --smoke" if smoke else ""))
    with open(cache_path, "r", encoding="utf-8") as f:
        cache = json.load(f)
    meta = {}
    if os.path.exists(meta_path):
        with open(meta_path, "r", encoding="utf-8") as f:
            meta = json.load(f)
    return cache, meta
