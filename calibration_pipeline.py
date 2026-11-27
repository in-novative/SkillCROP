#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Domain-Conditional Rank-K Calibration for Skill Retrieval.

Pipeline:
  Step 1: Global Centering (subtract skill mean μ_s)
  Step 2: K-Means clustering on centered+normalized queries
  Step 3: Union rank-K calibration
    - Per-cluster: pseudo top-1 → residual → PCA → Vc
    - Collect all Vc → orthonormalize → single projection on all skills + queries

Metrics: MAP, MRR, P@1, P@3, R@1, R@3, R@5, R@10, R@20, R@50, nDCG@5, nDCG@10

Usage:
  # Full pipeline (default: centering + K=6 clusters + rank-2)
  python calibration_pipeline.py

  # Disable centering
  python calibration_pipeline.py --no-centering

  # Custom cluster count and projection rank
  python calibration_pipeline.py --n-clusters 8 --proj-rank 2

  # Raw baseline (no calibration at all)
  python calibration_pipeline.py --no-centering --proj-rank 0
"""

import argparse
import hashlib
import json
import os
import tracemalloc
import time
import numpy as np
from collections import defaultdict
from contextlib import contextmanager

# ============================================================
# Config
# ============================================================
EMB_DIR = "embeddings"
DEFAULT_BLOCK_SIZE = 256
PROTOCOLS = ("inductive", "legacy-transductive")

ALL_METRICS = [
    "MAP", "MRR@10",
    "P@1", "P@3",
    "R@1", "R@3", "R@5", "R@10", "R@20", "R@50",
    "nDCG@5", "nDCG@10",
]

K_VALUES = [1, 3, 5, 10, 20, 50]


def _as_int_array(values, name):
    """Convert values to a one-dimensional integer index array."""
    arr = np.asarray(values, dtype=np.int64)
    if arr.ndim != 1:
        raise ValueError(f"{name} must be one-dimensional, got {arr.shape}")
    return arr


def _validate_index_array(indices, n_queries, name):
    indices = _as_int_array(indices, name)
    if len(indices) and (indices.min() < 0 or indices.max() >= n_queries):
        raise ValueError(f"{name} contains an index outside [0, {n_queries})")
    if len(np.unique(indices)) != len(indices):
        raise ValueError(f"{name} contains duplicate query indices")
    return indices


def _sha256_json(values):
    payload = json.dumps(list(values), ensure_ascii=False,
                         separators=(",", ":"), sort_keys=False).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def _query_ids(query_meta):
    """Return stable query ids, falling back to row ids when necessary."""
    ids = []
    for i, meta in enumerate(query_meta):
        value = None
        for key in ("query_id", "id", "uid", "queryId"):
            if isinstance(meta, dict) and key in meta:
                value = meta[key]
                break
        ids.append(str(value) if value is not None else f"row:{i}")
    if len(set(ids)) != len(ids):
        raise ValueError("query ids must be unique")
    return ids


def validate_inputs(skill_emb, query_emb, skill_ids, query_meta):
    """Fail early on malformed, non-finite, or misaligned inputs."""
    if not isinstance(skill_emb, np.ndarray) or skill_emb.ndim != 2:
        raise ValueError(f"skill embeddings must be a 2-D numpy array, got {type(skill_emb)}")
    if not isinstance(query_emb, np.ndarray) or query_emb.ndim != 2:
        raise ValueError(f"query embeddings must be a 2-D numpy array, got {type(query_emb)}")
    if skill_emb.shape[1] != query_emb.shape[1]:
        raise ValueError(f"embedding dimensions differ: skills={skill_emb.shape}, queries={query_emb.shape}")
    if skill_emb.shape[0] != len(skill_ids):
        raise ValueError(f"skill id count {len(skill_ids)} != skill rows {skill_emb.shape[0]}")
    if query_emb.shape[0] != len(query_meta):
        raise ValueError(f"query metadata count {len(query_meta)} != query rows {query_emb.shape[0]}")
    if len(skill_ids) == 0 or len(query_meta) == 0:
        raise ValueError("skill and query collections must both be non-empty")
    if len(set(map(str, skill_ids))) != len(skill_ids):
        raise ValueError("skill ids must be unique")
    if not np.isfinite(skill_emb).all() or not np.isfinite(query_emb).all():
        raise ValueError("embeddings contain NaN or Inf")
    skill_norms = np.linalg.norm(skill_emb, axis=1)
    query_norms = np.linalg.norm(query_emb, axis=1)
    if np.any(skill_norms == 0) or np.any(query_norms == 0):
        raise ValueError("zero-norm skill/query embeddings are not supported")
    _query_ids(query_meta)


def _read_split_values(data, index_keys, id_keys):
    """Read one split from either explicit indices or explicit query ids."""
    for key in index_keys:
        if key in data:
            return data[key], "indices"
    for key in id_keys:
        if key in data:
            return data[key], "ids"
    return None, None


def load_query_split(split_path, query_ids):
    """Load a JSON split manifest and return train/dev/test row indices.

    Supported keys are ``train_indices``/``dev_indices``/``test_indices`` or
    their ``*_query_ids`` counterparts. Short keys ``train``, ``dev`` and
    ``test`` are also accepted.
    """
    with open(split_path, "r", encoding="utf-8") as f:
        data = json.load(f)
    if not isinstance(data, dict):
        raise ValueError("split file must contain a JSON object")

    id_to_index = {str(qid): i for i, qid in enumerate(query_ids)}
    n_queries = len(query_ids)
    split_specs = {
        "train": (("train_indices", "train"), ("train_query_ids",)),
        "dev": (("dev_indices",), ("dev_query_ids", "dev")),
        "test": (("test_indices", "test"), ("test_query_ids",)),
    }
    output = {}
    for name, (index_keys, id_keys) in split_specs.items():
        values, value_type = _read_split_values(data, index_keys, id_keys)
        if values is None:
            values = []
            value_type = "indices"
        if value_type == "indices":
            output[name] = _validate_index_array(values, n_queries, name)
        else:
            try:
                output[name] = np.asarray([id_to_index[str(v)] for v in values], dtype=np.int64)
            except KeyError as exc:
                raise ValueError(f"unknown query id in {name} split: {exc.args[0]}") from exc

    all_parts = np.concatenate([output["train"], output["dev"], output["test"]])
    if len(np.unique(all_parts)) != len(all_parts):
        raise ValueError("train/dev/test splits overlap or contain duplicates")
    if len(all_parts) != n_queries:
        missing = sorted(set(range(n_queries)) - set(all_parts.tolist()))
        raise ValueError(f"split file does not cover all queries; missing {len(missing)} rows")
    return output


def make_query_split(n_queries, train_ratio=0.05, seed=42, split_path=None,
                     query_ids=None):
    """Create or load a deterministic global train/dev/test query split."""
    if split_path:
        if query_ids is None:
            raise ValueError("query_ids are required when loading a split file")
        split = load_query_split(split_path, query_ids)
    else:
        if not 0.0 < train_ratio < 1.0:
            raise ValueError(
                "train_ratio must be strictly between 0 and 1 for held-out evaluation; "
                "train_ratio=1.0 leaves no test queries")
        rng = np.random.default_rng(seed)
        perm = rng.permutation(n_queries)
        n_train = int(n_queries * train_ratio)
        n_train = min(max(n_train, 1), n_queries - 1)
        split = {
            "train": np.sort(perm[:n_train]),
            "dev": np.empty(0, dtype=np.int64),
            "test": np.sort(perm[n_train:]),
        }

    for name in ("train", "dev", "test"):
        split[name] = _validate_index_array(split[name], n_queries, name)
    if len(split["train"]) == 0 or len(split["test"]) == 0:
        raise ValueError("held-out evaluation requires non-empty train and test splits")
    return split


# ============================================================
# Data loading
# ============================================================
def load_embeddings(emb_dir):
    """Load pre-exported embeddings and metadata."""
    print("Loading embeddings ...")
    t0 = time.perf_counter()
    skill_emb = np.load(os.path.join(emb_dir, "skill_embeddings.npy"),
                        allow_pickle=False)
    query_emb = np.load(os.path.join(emb_dir, "query_embeddings.npy"),
                        allow_pickle=False)
    with open(os.path.join(emb_dir, "skill_ids.json"), "r") as f:
        skill_ids = json.load(f)
    with open(os.path.join(emb_dir, "query_meta.json"), "r") as f:
        query_meta = json.load(f)
    validate_inputs(skill_emb, query_emb, skill_ids, query_meta)
    print(f"  loaded in {time.perf_counter()-t0:.1f}s")
    print(f"  skill_emb: {skill_emb.shape} {skill_emb.dtype}")
    print(f"  query_emb: {query_emb.shape} {query_emb.dtype}")
    print(f"  n_skill_ids: {len(skill_ids)}")
    print(f"  n_query_meta: {len(query_meta)}")
    return skill_emb, query_emb, skill_ids, query_meta


def build_gold_sets(query_meta, skill_ids, return_stats=False):
    """Build per-query gold skill index sets.

    Returns:
        gold_index_sets: list[set[int]] — for each query, the set of skill
                         row-indices that are gold.
        ds_labels: list[str] — dataset name per query.
    """
    skill_id_to_idx = {str(sid): i for i, sid in enumerate(skill_ids)}
    gold_index_sets = []
    ds_labels = []
    missing_count = 0
    n_queries_with_gold = 0
    for meta in query_meta:
        if not isinstance(meta, dict):
            raise ValueError("each query metadata item must be a JSON object")
        ds_labels.append(meta.get("dataset", "UNKNOWN"))
        gold_ids = meta.get("skill_annotations", [])
        if gold_ids is None:
            gold_ids = []
        if not isinstance(gold_ids, list):
            raise ValueError("skill_annotations must be a list for every query")
        gold_idx = set()
        for gid in gold_ids:
            gid_key = str(gid)
            if gid_key in skill_id_to_idx:
                gold_idx.add(skill_id_to_idx[gid_key])
            else:
                missing_count += 1
        gold_index_sets.append(gold_idx)
        if gold_idx:
            n_queries_with_gold += 1
    if missing_count:
        print(f"  [warn] {missing_count} gold skill_ids not found in corpus")
    stats = {
        "n_queries": len(query_meta),
        "n_queries_with_gold": n_queries_with_gold,
        "n_queries_without_gold": len(query_meta) - n_queries_with_gold,
        "missing_gold_skill_ids": missing_count,
    }
    if return_stats:
        return gold_index_sets, ds_labels, stats
    return gold_index_sets, ds_labels


# ============================================================
# Retrieval metrics
# ============================================================
def evaluate_retrieval(rankings, gold_index_sets, ds_labels,
                       query_ids=None, return_details=False,
                       include_macro_dataset=False, group_labels=None):
    """Compute all retrieval metrics.

    Args:
        rankings: np.ndarray [Q, T] — skill row-indices, sorted by descending
                  relevance for each query.
        gold_index_sets: list[set[int]] — gold skill indices per query.
        ds_labels: list[str] — dataset name per query.

    Returns:
        dict: {dataset_name: {metric: value}} including "OVERALL".
    """
    rankings = np.asarray(rankings)
    if rankings.ndim != 2:
        raise ValueError(f"rankings must be 2-D, got {rankings.shape}")
    Q = len(gold_index_sets)
    T = rankings.shape[1]
    if len(ds_labels) != Q or rankings.shape[0] != Q:
        raise ValueError("rankings, gold_index_sets, and ds_labels are misaligned")
    if query_ids is None:
        query_ids = list(range(Q))
    if len(query_ids) != Q:
        raise ValueError("query_ids must have one entry per ranking")
    if group_labels is not None:
        if not isinstance(group_labels, dict):
            raise ValueError("group_labels must be a dict of name -> labels")
        for group_name, labels in group_labels.items():
            if len(labels) != Q:
                raise ValueError(f"group '{group_name}' is not aligned with rankings")

    # Per-query metric storage
    per_query = defaultdict(list)

    valid_indices = []
    per_query_records = []
    for qi in range(Q):
        gold = gold_index_sets[qi]
        if not gold:
            continue
        n_gold = len(gold)
        ranked = rankings[qi]

        m = _compute_single_query_metrics(ranked, gold, n_gold, T)
        for metric, val in m.items():
            per_query[metric].append(val)
        valid_indices.append(qi)
        record = {
            "query_index": int(qi),
            "query_id": str(query_ids[qi]),
            "dataset": str(ds_labels[qi]),
            "metrics": {metric: float(value) for metric, value in m.items()},
        }
        if group_labels is not None:
            record["groups"] = {
                str(name): str(labels[qi])
                for name, labels in group_labels.items()
            }
        per_query_records.append(record)

        # Tag dataset for grouping
        per_query["_ds"].append(ds_labels[qi])

    # Aggregate per-dataset and overall
    results = {}
    ds_array = np.array(per_query["_ds"])
    n_queries_with_gold = len(ds_array)
    unique_ds = sorted(set(ds_array.tolist())) if len(ds_array) else []

    for ds in unique_ds + ["OVERALL"]:
        mask = (ds_array == ds) if ds != "OVERALL" else \
               np.ones(n_queries_with_gold, dtype=bool)

        ds_metrics = {}
        for metric in ALL_METRICS:
            vals = [per_query[metric][i]
                    for i in range(n_queries_with_gold) if mask[i]]
            ds_metrics[metric] = float(np.mean(vals)) if vals else 0.0
        results[ds] = ds_metrics

    if include_macro_dataset and unique_ds:
        results["MACRO_DATASET"] = {
            metric: float(np.mean([results[ds][metric] for ds in unique_ds]))
            for metric in ALL_METRICS
        }

    if not return_details:
        return results

    details = {
        "stats": {
            "n_queries_total": int(Q),
            "n_queries_with_gold": int(len(valid_indices)),
            "n_queries_without_gold": int(Q - len(valid_indices)),
            "dataset_counts": {
                str(ds): int(sum(1 for record in per_query_records
                                 if record["dataset"] == str(ds)))
                for ds in unique_ds
            },
        },
        "valid_query_indices": [int(i) for i in valid_indices],
        "per_query": per_query_records,
        "metric_arrays": {
            metric: [record["metrics"][metric] for record in per_query_records]
            for metric in ALL_METRICS
        },
    }
    if group_labels is not None:
        group_metrics = {}
        for group_name in group_labels:
            group_metrics[group_name] = {}
            unique_groups = sorted({record["groups"][group_name]
                                     for record in per_query_records})
            for group_value in unique_groups:
                selected = [record for record in per_query_records
                            if record["groups"][group_name] == group_value]
                group_metrics[group_name][group_value] = {
                    metric: float(np.mean([record["metrics"][metric]
                                           for record in selected]))
                    for metric in ALL_METRICS
                }
        details["group_metrics"] = group_metrics
    return results, details


def paired_bootstrap_ci(values_a, values_b, n_boot=10000, seed=42,
                        alpha=0.05, batch_size=1024):
    """Paired bootstrap CI for the mean metric difference A - B.

    The two arrays must be aligned query-by-query. This helper is intentionally
    independent of the evaluator so saved per-query metrics can be compared
    after separate runs.
    """
    a = np.asarray(values_a, dtype=np.float64)
    b = np.asarray(values_b, dtype=np.float64)
    if a.ndim != 1 or b.ndim != 1 or len(a) != len(b) or len(a) == 0:
        raise ValueError("paired bootstrap inputs must be non-empty 1-D arrays of equal length")
    if not np.isfinite(a).all() or not np.isfinite(b).all():
        raise ValueError("paired bootstrap inputs contain NaN or Inf")
    if n_boot < 1 or not 0.0 < alpha < 1.0:
        raise ValueError("n_boot must be positive and alpha must be in (0, 1)")

    diff = a - b
    rng = np.random.default_rng(seed)
    boot_means = np.empty(n_boot, dtype=np.float64)
    for start in range(0, n_boot, batch_size):
        end = min(start + batch_size, n_boot)
        indices = rng.integers(0, len(diff), size=(end - start, len(diff)))
        boot_means[start:end] = diff[indices].mean(axis=1)
    ci_low, ci_high = np.quantile(boot_means, [alpha / 2, 1 - alpha / 2])
    p_two_sided = 2.0 * min(np.mean(boot_means <= 0),
                             np.mean(boot_means >= 0))
    return {
        "mean_delta": float(diff.mean()),
        "ci_low": float(ci_low),
        "ci_high": float(ci_high),
        "p_two_sided": float(min(1.0, p_two_sided)),
        "n_queries": int(len(diff)),
        "n_boot": int(n_boot),
        "seed": int(seed),
    }


def _compute_single_query_metrics(ranked, gold, n_gold, T):
    """Compute all metrics for a single query.

    Args:
        ranked: 1D array of skill indices, sorted by descending similarity.
        gold: set of gold skill indices.
        n_gold: len(gold).
        T: total number of retrieved items.
    """
    # Build relevance array (1 if gold, 0 otherwise) in ranked order
    rel = np.array([1.0 if idx in gold else 0.0 for idx in ranked])

    # --- Hit positions ---
    hit_positions = np.where(rel > 0)[0]  # 0-indexed positions of gold items

    metrics = {}

    # --- MRR@10 (reciprocal rank of first hit, only within top-10) ---
    if len(hit_positions) > 0 and hit_positions[0] < 10:
        metrics["MRR@10"] = 1.0 / (hit_positions[0] + 1)
    else:
        metrics["MRR@10"] = 0.0

    # --- Precision@K & Recall@K ---
    for k in K_VALUES:
        k_eff = min(k, T)
        n_hits_k = int(rel[:k_eff].sum())
        metrics[f"P@{k}"] = n_hits_k / k_eff
        metrics[f"R@{k}"] = n_hits_k / n_gold

    # Only keep requested P@1, P@3 (K_VALUES covers all R@K)
    # K_VALUES = [1,3,5,10,20,50] covers R@1..R@50 and P@1..P@50
    # We filter to the required metrics later

    # --- MAP (Average Precision) ---
    # AP = (1/n_gold) * sum_{k: rel[k]=1} Precision@k
    if len(hit_positions) > 0:
        ap_sum = 0.0
        for rank_i, pos in enumerate(hit_positions):
            # number of hits in positions 0..pos = rank_i + 1
            precision_at_pos = (rank_i + 1) / (pos + 1)
            ap_sum += precision_at_pos
        metrics["MAP"] = ap_sum / n_gold
    else:
        metrics["MAP"] = 0.0

    # --- nDCG@K ---
    for k in [5, 10]:
        k_eff = min(k, T)
        dcg = 0.0
        for i in range(k_eff):
            if rel[i] > 0:
                dcg += 1.0 / np.log2(i + 2)  # i+2 because log2(1)=0
        # IDCG: ideal ranking has all gold in first positions
        idcg = 0.0
        n_ideal = min(n_gold, k_eff)
        for i in range(n_ideal):
            idcg += 1.0 / np.log2(i + 2)
        metrics[f"nDCG@{k}"] = dcg / idcg if idcg > 0 else 0.0

    # Filter to ALL_METRICS only
    return {m: metrics[m] for m in ALL_METRICS if m in metrics}


# ============================================================
# Step 1: Global Centering
# ============================================================
def apply_centering(skill_emb, query_emb, return_mean=False):
    """Subtract skill global mean from both skill and query embeddings.

    Returns centered copies; originals are not modified.
    """
    mu_s = skill_emb.mean(axis=0)
    skill_c = skill_emb - mu_s
    query_c = query_emb - mu_s
    print(f"  μ_s norm: {np.linalg.norm(mu_s):.6f}")
    print(f"  μ_q-μ_s offset norm: {np.linalg.norm(query_emb.mean(axis=0) - mu_s):.6f}")
    if return_mean:
        return skill_c, query_c, mu_s
    return skill_c, query_c


# ============================================================
# Step 2: K-Means Clustering
# ============================================================
def fit_query_clusters(query_emb, fit_indices, n_clusters, seed=42):
    """Fit K-Means on a query subset and assign labels to all queries.

    The fit subset must contain only calibration/train queries in the strict
    inductive protocol. Clustering uses L2-normalized query embeddings.
    """
    from sklearn.cluster import KMeans

    query_emb = np.asarray(query_emb)
    if query_emb.ndim != 2:
        raise ValueError(f"query embeddings must be 2-D, got {query_emb.shape}")
    fit_indices = _validate_index_array(fit_indices, len(query_emb), "fit_indices")
    if n_clusters < 1:
        raise ValueError("n_clusters must be positive")
    if len(fit_indices) < n_clusters:
        raise ValueError(f"need at least n_clusters={n_clusters} fit queries, got {len(fit_indices)}")

    q_norm = l2_normalize_rows(query_emb.astype(np.float32, copy=False))
    t0 = time.perf_counter()
    km = KMeans(n_clusters=n_clusters, random_state=seed, n_init=10)
    km.fit(q_norm[fit_indices])
    labels = km.predict(q_norm)
    print(f"  K-Means (K={n_clusters}) fit on {len(fit_indices)} queries "
          f"and assigned {len(labels)} queries in {time.perf_counter()-t0:.1f}s")

    # Print cluster size distribution
    for c in range(n_clusters):
        n_all = int((labels == c).sum())
        n_fit = int((labels[fit_indices] == c).sum())
        print(f"    cluster {c}: fit={n_fit}, all={n_all} queries")
    return labels, km


def cluster_queries(query_emb, n_clusters, seed=42):
    """Backward-compatible transductive K-Means wrapper.

    New experiments should call :func:`fit_query_clusters` with explicit
    train indices. This wrapper remains for existing baseline scripts.
    """
    fit_indices = np.arange(len(query_emb), dtype=np.int64)
    labels, _ = fit_query_clusters(query_emb, fit_indices, n_clusters, seed)
    return labels


def eval_clustering_quality(labels, ds_labels):
    """Compute purity, ARI, NMI against dataset labels (for diagnostics)."""
    from sklearn.metrics import (adjusted_rand_score, normalized_mutual_info_score)

    ds_map = {ds: i for i, ds in enumerate(sorted(set(ds_labels)))}
    ds_int = np.array([ds_map[d] for d in ds_labels])

    ari = adjusted_rand_score(ds_int, labels)
    nmi = normalized_mutual_info_score(ds_int, labels)

    # Purity
    labels_arr = np.array(labels)
    n = len(labels_arr)
    purity_sum = 0
    for c in range(labels_arr.max() + 1):
        mask = labels_arr == c
        if mask.sum() == 0:
            continue
        ds_in_cluster = ds_int[mask]
        majority = np.bincount(ds_in_cluster).max()
        purity_sum += majority
    purity = purity_sum / n

    print(f"  Clustering quality: Purity={purity:.3f}  ARI={ari:.3f}  NMI={nmi:.3f}")
    return purity, ari, nmi


# ============================================================
# Step 3: Union Rank-K Calibration
# ============================================================
def l2_normalize_rows(X):
    """L2-normalize each row of X."""
    X = np.asarray(X)
    if X.ndim != 2:
        raise ValueError(f"expected a 2-D array, got {X.shape}")
    norms = np.linalg.norm(X, axis=1, keepdims=True)
    if np.any(norms == 0):
        raise ValueError("cannot normalize zero-norm rows")
    return X / norms


def retrieve_topk(query_emb, skill_emb, top_k, block_size=DEFAULT_BLOCK_SIZE):
    """Cosine retrieval with bounded query blocks and stable top-k sorting.

    Returns rankings [Q, min(top_k, n_skills)]. Similarity buffers use
    float32 to reduce peak memory; calibration statistics remain float64.
    """
    if top_k < 1:
        raise ValueError("top_k must be positive")
    if block_size < 1:
        raise ValueError("block_size must be positive")
    query_emb = np.asarray(query_emb)
    skill_emb = np.asarray(skill_emb)
    if query_emb.ndim != 2 or skill_emb.ndim != 2:
        raise ValueError("query_emb and skill_emb must both be 2-D")
    if query_emb.shape[1] != skill_emb.shape[1]:
        raise ValueError("query and skill embedding dimensions differ")
    if len(skill_emb) == 0:
        raise ValueError("skill collection must be non-empty")

    q = l2_normalize_rows(query_emb.astype(np.float32, copy=False))
    s = l2_normalize_rows(skill_emb.astype(np.float32, copy=False))

    Q = q.shape[0]
    k = min(top_k, s.shape[0])
    rankings = np.empty((Q, k), dtype=np.int64)
    step = block_size
    for start in range(0, Q, step):
        end = min(start + step, Q)
        sims = q[start:end] @ s.T  # [b, N]
        part = np.argpartition(-sims, k - 1, axis=1)[:, :k]
        row = np.arange(end - start)[:, None]
        order = np.argsort(-sims[row, part], axis=1, kind="stable")
        rankings[start:end] = part[row, order]
    return rankings


def retrieve_topk_faiss(query_emb, skill_emb, top_k, index_type="flat",
                        hnsw_m=32, nprobe=16):
    """Retrieve with FAISS using flat, HNSW, or IVF inner-product indices.

    Embeddings are L2-normalized, so inner product is cosine similarity.
    ``flat`` is an exact FAISS reference; ``hnsw`` and ``ivf`` provide ANN
    alternatives for deployment latency measurements.
    """
    try:
        import faiss
    except ImportError as exc:
        raise RuntimeError(
            "FAISS retrieval requested but faiss is not installed") from exc
    if top_k < 1:
        raise ValueError("top_k must be positive")
    if index_type not in {"flat", "hnsw", "ivf"}:
        raise ValueError("index_type must be one of: flat, hnsw, ivf")

    q = l2_normalize_rows(np.asarray(query_emb).astype(np.float32, copy=False))
    s = l2_normalize_rows(np.asarray(skill_emb).astype(np.float32, copy=False))
    d = s.shape[1]
    if index_type == "flat":
        index = faiss.IndexFlatIP(d)
    elif index_type == "hnsw":
        if hnsw_m < 1:
            raise ValueError("hnsw_m must be positive")
        index = faiss.IndexHNSWFlat(d, int(hnsw_m), faiss.METRIC_INNER_PRODUCT)
        index.hnsw.efSearch = max(int(top_k), int(nprobe))
    else:
        if nprobe < 1:
            raise ValueError("nprobe must be positive")
        nlist = min(max(1, int(np.sqrt(len(s)))), len(s))
        quantizer = faiss.IndexFlatIP(d)
        index = faiss.IndexIVFFlat(quantizer, d, nlist,
                                   faiss.METRIC_INNER_PRODUCT)
        index.train(s)
        index.nprobe = min(int(nprobe), nlist)
    index.add(s)
    _, indices = index.search(q, min(top_k, len(s)))
    return indices.astype(np.int64, copy=False)


def retrieve_topk_backend(query_emb, skill_emb, top_k,
                          retrieval_backend="numpy", block_size=DEFAULT_BLOCK_SIZE):
    """Dispatch retrieval to NumPy or an optional FAISS backend."""
    if retrieval_backend == "numpy":
        return retrieve_topk(query_emb, skill_emb, top_k, block_size)
    if retrieval_backend.startswith("faiss-"):
        return retrieve_topk_faiss(
            query_emb, skill_emb, top_k,
            index_type=retrieval_backend.split("-", 1)[1])
    raise ValueError("retrieval_backend must be numpy, faiss-flat, faiss-hnsw, or faiss-ivf")


def apply_low_rank_projection(embeddings, directions, block_size=4096):
    """Apply I - V V^T without materializing a D-by-D projection matrix."""
    X = np.asarray(embeddings)
    V = np.asarray(directions)
    if X.ndim != 2 or V.ndim != 2:
        raise ValueError("embeddings and directions must both be 2-D")
    if X.shape[1] != V.shape[0]:
        raise ValueError(f"projection dimensions differ: X={X.shape}, V={V.shape}")
    if block_size < 1:
        raise ValueError("block_size must be positive")
    if V.shape[1] == 0:
        return X.astype(np.float32, copy=True)

    X32 = X.astype(np.float32, copy=False)
    V32 = V.astype(np.float32, copy=False)
    output = np.empty_like(X32, dtype=np.float32)
    for start in range(0, len(X32), block_size):
        end = min(start + block_size, len(X32))
        block = X32[start:end]
        output[start:end] = block - (block @ V32) @ V32.T
    return output


def apply_calibration(embeddings, artifact, block_size=4096):
    """Center and project new skills or queries using a saved artifact."""
    if "mu_s" not in artifact or "directions" not in artifact:
        raise ValueError("artifact must contain mu_s and directions")
    X = np.asarray(embeddings)
    mu_s = np.asarray(artifact["mu_s"])
    if X.ndim != 2 or mu_s.ndim != 1 or X.shape[1] != len(mu_s):
        raise ValueError("embedding dimensions do not match artifact mean")
    centered = X.astype(np.float32, copy=False) - mu_s.astype(np.float32, copy=False)
    return apply_low_rank_projection(centered, artifact["directions"], block_size)


def apply_calibration_to_new_query(query_emb, artifact, block_size=4096):
    """Deployment convenience wrapper for one or more new queries."""
    return apply_calibration(query_emb, artifact, block_size)


def apply_calibration_to_new_skills(skill_emb, artifact, block_size=4096):
    """Deployment convenience wrapper for one or more newly added skills."""
    return apply_calibration(skill_emb, artifact, block_size)


def assign_query_clusters(query_emb, artifact):
    """Assign new queries using K-Means centers saved in an artifact.

    Replicates sklearn ``KMeans.predict`` exactly: K-Means was fitted on
    L2-normalized centered queries with Euclidean distance, so assignment
    must minimize the squared Euclidean distance to the (non-unit) centers.
    For a normalized query x and center c,
    ||x - c||^2 = 1 + ||c||^2 - 2 x.c, which is NOT equivalent to
    argmax cosine unless ||c|| is constant across clusters.
    """
    centers = np.asarray(artifact.get("cluster_centers"))
    if centers.ndim != 2 or centers.shape[0] == 0:
        raise ValueError("artifact does not contain K-Means cluster centers")
    X = np.asarray(query_emb)
    mu_s = np.asarray(artifact["mu_s"])
    if X.ndim != 2 or X.shape[1] != len(mu_s):
        raise ValueError("query dimensions do not match artifact mean")
    q_norm = l2_normalize_rows(
        X.astype(np.float32, copy=False) - mu_s.astype(np.float32, copy=False))
    c_sq = (centers.astype(np.float32) ** 2).sum(axis=1)
    d2 = 1.0 + c_sq[None, :] - 2.0 * (q_norm @ centers.T.astype(np.float32))
    return np.argmin(d2, axis=1)


def calibrate_and_retrieve(skill_centered, query_centered, cluster_labels,
                           n_clusters, proj_rank, top_k,
                           train_ratio=0.05, seed=42,
                           train_indices=None, test_indices=None,
                           cluster_centers=None, block_size=DEFAULT_BLOCK_SIZE,
                           retrieval_backend="numpy", return_artifact=False):
    """Fit union rank-K calibration on train queries and retrieve test queries.

    ``train_indices`` and ``test_indices`` are required by the new inductive
    main path. When both are omitted, the old per-cluster split is retained
    only for backwards compatibility with legacy callers. New experiments
    should always pass explicit indices.
    """
    if proj_rank < 0:
        raise ValueError("proj_rank must be non-negative")
    if len(cluster_labels) != len(query_centered):
        raise ValueError("cluster_labels and query_centered are misaligned")
    if train_indices is None and test_indices is None:
        # Legacy fallback: this path is intentionally not used by main().
        if not 0.0 < train_ratio < 1.0:
            raise ValueError(
                "implicit legacy split requires train_ratio in (0, 1); "
                "train_ratio=1.0 has no held-out queries")
        train_indices_list = []
        test_indices_list = []
        for c in range(n_clusters):
            q_indices = np.where(np.asarray(cluster_labels) == c)[0]
            if len(q_indices) == 0:
                continue
            rng = np.random.RandomState(seed + c)
            perm = rng.permutation(len(q_indices))
            n_train = int(len(q_indices) * train_ratio)
            n_train = min(max(n_train, 1), len(q_indices) - 1)
            train_indices_list.append(q_indices[perm[:n_train]])
            test_indices_list.append(q_indices[perm[n_train:]])
        train_indices = np.concatenate(train_indices_list)
        test_indices = np.concatenate(test_indices_list)
    elif train_indices is None or test_indices is None:
        raise ValueError("train_indices and test_indices must be provided together")

    train_indices = _validate_index_array(train_indices, len(query_centered), "train_indices")
    test_indices = _validate_index_array(test_indices, len(query_centered), "test_indices")
    if np.intersect1d(train_indices, test_indices).size:
        raise ValueError("train_indices and test_indices overlap")
    if len(test_indices) == 0:
        raise ValueError("test_indices must be non-empty for retrieval evaluation")

    skill_f64 = np.asarray(skill_centered, dtype=np.float64)
    query_f64 = np.asarray(query_centered, dtype=np.float64)
    if skill_f64.ndim != 2 or query_f64.ndim != 2:
        raise ValueError("skill_centered and query_centered must be 2-D")
    if skill_f64.shape[1] != query_f64.shape[1]:
        raise ValueError("skill and query dimensions differ")
    skill_norm = l2_normalize_rows(skill_f64.astype(np.float32))

    # proj_rank == 0 is a valid centering-only/raw evaluation, but it still
    # evaluates only the explicit held-out queries in the new protocol.
    if proj_rank == 0:
        query_proj = query_f64[test_indices]
        rankings = retrieve_topk_backend(
            query_proj, skill_f64, top_k, retrieval_backend, block_size)
        artifact = {
            "directions": np.empty((skill_f64.shape[1], 0), dtype=np.float32),
            "cluster_centers": (np.asarray(cluster_centers, dtype=np.float32)
                                 if cluster_centers is not None else
                                 np.empty((0, skill_f64.shape[1]), dtype=np.float32)),
            "retained_rank": 0,
            "requested_rank": 0,
            "n_clusters": int(n_clusters),
            "projection_mode": "none",
            "retrieval_backend": retrieval_backend,
            "cluster_diagnostics": [],
        }
        print(f"  no projection (proj_rank=0), direct retrieval on "
              f"{len(test_indices)} held-out queries")
        if return_artifact:
            return rankings, test_indices, artifact
        return rankings, test_indices

    all_directions = []
    cluster_diagnostics = []
    total_train = 0

    cluster_labels = np.asarray(cluster_labels)
    for c in range(n_clusters):
        cluster_train = train_indices[cluster_labels[train_indices] == c]
        cluster_test = test_indices[cluster_labels[test_indices] == c]
        if len(cluster_train) == 0:
            print(f"    cluster {c}: skipped (no train queries)")
            continue
        if len(cluster_train) < proj_rank + 1:
            print(f"    cluster {c}: skipped (train={len(cluster_train)} "
                  f"< requested rank+1={proj_rank + 1})")
            continue

        total_train += len(cluster_train)
        q_train = query_f64[cluster_train]

        # Blockwise pseudo top-1 matching avoids a full n_train-by-M matrix.
        pseudo_rankings = retrieve_topk_backend(
            q_train, skill_f64, 1, retrieval_backend, block_size)
        pseudo_top1 = pseudo_rankings[:, 0]
        residuals = q_train - skill_f64[pseudo_top1]

        n_train = len(cluster_train)
        covariance = residuals.T @ residuals / n_train
        eigenvalues, eigenvectors = np.linalg.eigh(covariance)
        effective_rank = min(proj_rank, eigenvectors.shape[1])
        top_indices = np.argsort(eigenvalues)[::-1][:effective_rank]
        Vc = eigenvectors[:, top_indices]
        all_directions.append(Vc)

        captured = float(eigenvalues[top_indices].sum())
        total_energy = float(np.trace(covariance))
        energy_ratio = captured / total_energy if total_energy > 0 else 0.0
        cluster_diagnostics.append({
            "cluster": int(c),
            "n_train": int(len(cluster_train)),
            "n_test": int(len(cluster_test)),
            "requested_rank": int(proj_rank),
            "effective_rank": int(effective_rank),
            "eigenvalues": [float(x) for x in eigenvalues[top_indices]],
            "captured_energy_ratio": float(energy_ratio),
        })
        print(f"    cluster {c}: train={len(cluster_train)}, "
              f"test={len(cluster_test)} | "
              f"top-{effective_rank} eig = {eigenvalues[top_indices]} | "
              f"energy = {energy_ratio*100:.1f}%")

    if not all_directions:
        raise ValueError("no cluster had enough train queries to estimate directions")

    V_all = np.hstack(all_directions)
    # SVD gives a numerically stable rank-revealing basis and avoids the
    # column-order sensitivity of filtering a non-pivoted QR diagonal.
    U, singular_values, _ = np.linalg.svd(V_all, full_matrices=False)
    relative_tol = np.finfo(np.float32).eps * max(V_all.shape) * (
        singular_values[0] if len(singular_values) else 0.0)
    retained = singular_values > max(relative_tol, 1e-7)
    V_ortho = U[:, retained].astype(np.float32, copy=False)
    print(f"  Union: {V_all.shape[1]} collected → "
          f"{V_ortho.shape[1]} orthonormal basis vectors")

    # Single skill representation, computed blockwise with low-rank algebra.
    skill_proj = apply_low_rank_projection(skill_f64, V_ortho, block_size)
    query_proj = apply_low_rank_projection(query_f64[test_indices], V_ortho,
                                           block_size)
    test_rankings = retrieve_topk_backend(
        query_proj, skill_proj, top_k, retrieval_backend, block_size)

    artifact = {
        "directions": V_ortho,
        "cluster_centers": (np.asarray(cluster_centers, dtype=np.float32)
                             if cluster_centers is not None else
                             np.empty((0, skill_f64.shape[1]), dtype=np.float32)),
        "retained_rank": int(V_ortho.shape[1]),
        "requested_rank": int(proj_rank),
        "n_clusters": int(n_clusters),
        "projection_mode": "union",
        "retrieval_backend": retrieval_backend,
        "cluster_diagnostics": cluster_diagnostics,
        "singular_values": [float(x) for x in singular_values],
        "n_train_used": int(total_train),
        "n_test": int(len(test_indices)),
    }
    print(f"  total: train={total_train}, test={len(test_indices)} queries")
    print(f"  single skill matrix: {skill_proj.shape}")

    if return_artifact:
        return test_rankings, test_indices, artifact
    return test_rankings, test_indices


def _process_memory_mb():
    """Return current RSS in MiB when psutil is available."""
    try:
        import psutil
        return float(psutil.Process(os.getpid()).memory_info().rss / (1024 ** 2))
    except ImportError:
        return None


@contextmanager
def record_stage(runtime, name):
    """Record wall time and best-effort memory information for one stage."""
    start = time.perf_counter()
    before_rss = _process_memory_mb()
    if tracemalloc.is_tracing():
        tracemalloc.reset_peak()
    try:
        yield
    finally:
        current_py, peak_py = tracemalloc.get_traced_memory() if tracemalloc.is_tracing() else (0, 0)
        after_rss = _process_memory_mb()
        runtime[name] = {
            "wall_seconds": float(time.perf_counter() - start),
            "rss_before_mib": before_rss,
            "rss_after_mib": after_rss,
            "python_peak_mib": float(peak_py / (1024 ** 2)) if tracemalloc.is_tracing() else None,
            "python_current_mib": float(current_py / (1024 ** 2)) if tracemalloc.is_tracing() else None,
        }


def save_calibration_artifact(artifact, out_path):
    """Save reusable calibration arrays and JSON metadata in a compressed NPZ."""
    if "mu_s" not in artifact or "directions" not in artifact:
        raise ValueError("artifact must contain mu_s and directions")
    os.makedirs(os.path.dirname(out_path) if os.path.dirname(out_path) else ".",
                exist_ok=True)
    array_keys = {"mu_s", "directions", "cluster_centers"}
    arrays = {
        key: np.asarray(artifact.get(key, np.empty((0,), dtype=np.float32)))
        for key in array_keys
    }
    metadata = {
        key: value for key, value in artifact.items() if key not in array_keys
    }
    with open(out_path, "wb") as f:
        np.savez_compressed(f, **arrays,
                            metadata=json.dumps(metadata, ensure_ascii=False))
    print(f"Calibration artifact saved to {out_path}")


def load_calibration_artifact(path):
    """Load an artifact written by :func:`save_calibration_artifact`."""
    with np.load(path, allow_pickle=False) as data:
        artifact = {
            "mu_s": np.asarray(data["mu_s"]),
            "directions": np.asarray(data["directions"]),
            "cluster_centers": np.asarray(data["cluster_centers"]),
        }
        if "metadata" in data:
            metadata = data["metadata"].item()
            artifact.update(json.loads(str(metadata)))
    return artifact


def legacy_cluster_split_indices(cluster_labels, n_clusters, train_ratio, seed):
    """Reproduce the historical per-cluster random split for old results."""
    if not 0.0 < train_ratio < 1.0:
        raise ValueError("legacy cluster split requires train_ratio in (0, 1)")
    train_parts = []
    test_parts = []
    labels = np.asarray(cluster_labels)
    for c in range(n_clusters):
        q_indices = np.where(labels == c)[0]
        if len(q_indices) < 2:
            continue
        rng = np.random.RandomState(seed + c)
        perm = rng.permutation(len(q_indices))
        n_train = int(len(q_indices) * train_ratio)
        n_train = min(max(n_train, 1), len(q_indices) - 1)
        train_parts.append(q_indices[perm[:n_train]])
        test_parts.append(q_indices[perm[n_train:]])
    if not train_parts or not test_parts:
        raise ValueError("legacy cluster split produced an empty train/test split")
    return np.concatenate(train_parts), np.concatenate(test_parts)


# ============================================================
# Output helpers
# ============================================================
def print_results_table(results, title="Results"):
    """Print metrics table (datasets × metrics)."""
    ds_names = [k for k in results.keys() if k != "OVERALL"] + ["OVERALL"]
    print("\n" + "=" * 120)
    print(f"  {title}  (values in %)")
    print("=" * 120)

    # Header
    header = f"{'dataset':<16}"
    for m in ALL_METRICS:
        header += f" | {m:>8}"
    print(header)
    print("-" * 120)

    for ds in ds_names:
        line = f"{ds:<16}"
        for m in ALL_METRICS:
            val = results[ds].get(m, 0.0) * 100
            line += f" | {val:>8.2f}"
        print(line)


def write_results_json(results, config, out_path, metadata=None):
    """Write results, configuration, and reproducibility metadata to JSON."""
    output = {
        "config": config,
        "metrics": results,
    }
    if metadata is not None:
        output["metadata"] = metadata
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(output, f, indent=2, ensure_ascii=False)
    print(f"\nResults saved to {out_path}")


# ============================================================
# CLI
# ============================================================
def parse_args():
    parser = argparse.ArgumentParser(
        description="Domain-Conditional Rank-K Calibration Pipeline")
    parser.add_argument("--emb-dir", default=EMB_DIR,
                        help="Directory containing exported embeddings")
    parser.add_argument("--no-centering", action="store_true",
                        help="Skip Step 1 (global centering)")
    parser.add_argument("--n-clusters", type=int, default=6,
                        help="Number of K-Means clusters (Step 2)")
    parser.add_argument("--proj-rank", type=int, default=2,
                        help="Number of principal components to project out "
                             "per cluster (0 = no projection, Step 3)")
    parser.add_argument("--train-ratio", type=float, default=0.05,
                        help="Fraction of queries used for calibration when "
                             "--split-file is not supplied. Must be in (0, 1) "
                             "for held-out evaluation. Default: 0.05")
    parser.add_argument("--split-file", default=None,
                        help="JSON manifest containing train/dev/test indices "
                             "or query ids")
    parser.add_argument("--protocol", choices=PROTOCOLS, default="inductive",
                        help="Evaluation protocol; inductive is the default. "
                             "legacy-transductive reproduces the old split")
    parser.add_argument("--seed", type=int, default=42,
                        help="Random seed for K-Means and generated split")
    parser.add_argument("--top-k", type=int, default=1000,
                        help="Top-K retrieval depth")
    parser.add_argument("--block-size", type=int, default=DEFAULT_BLOCK_SIZE,
                        help="Query block size for retrieval and pseudo-pairing")
    parser.add_argument("--retrieval-backend",
                        choices=("numpy", "faiss-flat", "faiss-hnsw", "faiss-ivf"),
                        default="numpy",
                        help="Retrieval backend; FAISS backends require faiss")
    parser.add_argument("--output", default=None,
                        help="Output JSON path (default: results/Calib_....json)")
    parser.add_argument("--artifact-output", default=None,
                        help="Calibration artifact NPZ path (default: beside output)")
    parser.add_argument("--no-save-per-query", action="store_true",
                        help="Do not save per-query metric arrays in the output JSON")
    return parser.parse_args()


# ============================================================
# Main
# ============================================================
def main():
    args = parse_args()
    use_centering = not args.no_centering
    n_clusters = args.n_clusters
    proj_rank = args.proj_rank

    if args.protocol == "legacy-transductive" and args.split_file:
        raise ValueError("--split-file cannot be combined with legacy-transductive protocol")
    if n_clusters < 1:
        raise ValueError("--n-clusters must be positive")
    if proj_rank < 0:
        raise ValueError("--proj-rank must be non-negative")
    if args.top_k < 1 or args.block_size < 1:
        raise ValueError("--top-k and --block-size must be positive")

    print("=" * 78)
    print("Domain-Conditional Rank-K Calibration Pipeline")
    print(f"  centering:    {use_centering}")
    print(f"  n_clusters:   {n_clusters}")
    print(f"  proj_rank:    {proj_rank}")
    print(f"  train_ratio:  {args.train_ratio}")
    print(f"  seed:         {args.seed}")
    print(f"  protocol:     {args.protocol}")
    print(f"  retrieval:    {args.retrieval_backend}")
    print("=" * 78)

    runtime = {}
    tracemalloc.start()
    try:
        # ---- load data ----
        with record_stage(runtime, "load_embeddings"):
            skill_emb, query_emb, skill_ids, query_meta = load_embeddings(args.emb_dir)
            query_ids = _query_ids(query_meta)

        with record_stage(runtime, "build_gold_sets"):
            gold_index_sets, ds_labels, gold_stats = build_gold_sets(
                query_meta, skill_ids, return_stats=True)

        # ---- Explicit global split before clustering ----
        with record_stage(runtime, "make_query_split"):
            if args.protocol == "inductive":
                split = make_query_split(
                    len(query_emb), args.train_ratio, args.seed,
                    split_path=args.split_file, query_ids=query_ids)
            else:
                split = None

        # ---- Step 1: Centering ----
        with record_stage(runtime, "centering"):
            if use_centering:
                print("\n--- Step 1: Global Centering ---")
                skill_work, query_work, mu_s = apply_centering(
                    skill_emb, query_emb, return_mean=True)
            else:
                print("\n--- Step 1: SKIPPED (no centering) ---")
                skill_work, query_work = skill_emb.copy(), query_emb.copy()
                mu_s = np.zeros(skill_emb.shape[1], dtype=skill_emb.dtype)

        # ---- Step 2: Fit clustering only on calibration queries ----
        cluster_diagnostics = {}
        if proj_rank > 0:
            print("\n--- Step 2: Query Clustering ---")
            with record_stage(runtime, "clustering"):
                if args.protocol == "inductive":
                    cluster_fit_indices = split["train"]
                else:
                    cluster_fit_indices = np.arange(len(query_emb), dtype=np.int64)
                cluster_labels, cluster_model = fit_query_clusters(
                    query_work, cluster_fit_indices, n_clusters, args.seed)
                purity, ari, nmi = eval_clustering_quality(cluster_labels, ds_labels)
                cluster_diagnostics = {
                    "fit_indices_count": int(len(cluster_fit_indices)),
                    "purity": float(purity),
                    "ari": float(ari),
                    "nmi": float(nmi),
                    "fit_cluster_counts": [int(x) for x in np.bincount(
                        cluster_labels[cluster_fit_indices], minlength=n_clusters)],
                    "all_cluster_counts": [int(x) for x in np.bincount(
                        cluster_labels, minlength=n_clusters)],
                }
        else:
            cluster_labels = np.zeros(len(query_emb), dtype=np.int64)
            cluster_model = None

        # ---- Select fit/evaluation indices ----
        if args.protocol == "inductive":
            train_indices = split["train"]
            test_global_indices = split["test"]
        elif proj_rank > 0:
            train_indices, test_global_indices = legacy_cluster_split_indices(
                cluster_labels, n_clusters, args.train_ratio, args.seed)
        else:
            train_indices = np.empty(0, dtype=np.int64)
            test_global_indices = np.arange(len(query_emb), dtype=np.int64)

        # ---- Step 3: Calibration + Retrieval ----
        print(f"\n--- Step 3: Rank-{proj_rank} Calibration ---")
        if proj_rank == 0:
            print("  (proj_rank=0: no projection, held-out retrieval only)")
        else:
            print(f"  (train={len(train_indices)} / test={len(test_global_indices)} queries)")
            if args.protocol == "legacy-transductive":
                print("  [warn] legacy-transductive protocol: test queries informed K-Means")
            print("  (union mode: per-cluster Vc collected → SVD rank reduction → "
                  "single low-rank projection)")
        with record_stage(runtime, "calibration_and_retrieval"):
            test_rankings, test_global_indices, artifact = calibrate_and_retrieve(
                skill_work, query_work, cluster_labels,
                n_clusters, proj_rank, args.top_k,
                train_ratio=args.train_ratio, seed=args.seed,
                train_indices=train_indices, test_indices=test_global_indices,
                cluster_centers=(cluster_model.cluster_centers_
                                 if cluster_model is not None else None),
                block_size=args.block_size,
                retrieval_backend=args.retrieval_backend,
                return_artifact=True,
            )

        # ---- Evaluate on held-out queries only ----
        print(f"\n--- Evaluation (on {len(test_global_indices)} test queries) ---")
        test_gold = [gold_index_sets[i] for i in test_global_indices]
        test_ds = [ds_labels[i] for i in test_global_indices]
        test_query_ids = [query_ids[i] for i in test_global_indices]
        with record_stage(runtime, "evaluation"):
            results, eval_details = evaluate_retrieval(
                test_rankings, test_gold, test_ds,
                query_ids=test_query_ids, return_details=True,
                include_macro_dataset=True,
                group_labels={"dataset": test_ds})
        print_results_table(results, title=f"Calib(protocol={args.protocol}, "
                                 f"centering={use_centering}, K={n_clusters}, "
                                 f"rank={proj_rank})")

        # ---- Save results and reusable artifact ----
        out_name = args.output or (
            f"results/Calib_c{int(use_centering)}_K{n_clusters}_r{proj_rank}.json")
        artifact_name = args.artifact_output or os.path.splitext(out_name)[0] + ".npz"
        artifact["mu_s"] = np.asarray(mu_s, dtype=np.float32)
        artifact["protocol"] = args.protocol
        artifact["seed"] = int(args.seed)
        artifact["query_ids_hash"] = _sha256_json(query_ids)
        artifact["train_query_ids_hash"] = _sha256_json(
            [query_ids[i] for i in train_indices])
        artifact["test_query_ids_hash"] = _sha256_json(test_query_ids)

        with record_stage(runtime, "save_artifact"):
            save_calibration_artifact(artifact, artifact_name)

        config = {
            "centering": use_centering,
            "n_clusters": n_clusters,
            "proj_rank": proj_rank,
            "train_ratio": args.train_ratio,
            "seed": args.seed,
            "top_k": args.top_k,
            "block_size": args.block_size,
            "retrieval_backend": args.retrieval_backend,
            "protocol": args.protocol,
            "split_file": args.split_file,
            "n_skills": int(skill_emb.shape[0]),
            "n_queries": int(query_emb.shape[0]),
            "n_queries_total": int(query_emb.shape[0]),
            "n_queries_train": int(len(train_indices)),
            "n_queries_dev": int(len(split["dev"])) if split is not None else 0,
            "n_queries_test": int(len(test_global_indices)),
            "n_eval_with_gold": int(eval_details["stats"]["n_queries_with_gold"]),
            "emb_dim": int(skill_emb.shape[1]),
            "artifact_path": artifact_name,
        }
        split_metadata = {
            "train_indices": [int(i) for i in train_indices],
            "dev_indices": ([int(i) for i in split["dev"]]
                            if split is not None else []),
            "test_indices": [int(i) for i in test_global_indices],
            "train_query_ids": [query_ids[i] for i in train_indices],
            "dev_query_ids": ([query_ids[i] for i in split["dev"]]
                               if split is not None else []),
            "test_query_ids": test_query_ids,
            "all_query_ids_hash": _sha256_json(query_ids),
        }
        metadata = {
            "runtime": runtime,
            "gold": gold_stats,
            "split": split_metadata,
            "clustering": cluster_diagnostics,
            "calibration": {
                key: value for key, value in artifact.items()
                if key not in {"mu_s", "directions", "cluster_centers"}
            },
        }
        if not args.no_save_per_query:
            metadata["evaluation"] = eval_details

        with record_stage(runtime, "save_results"):
            write_results_json(results, config, out_name, metadata)

        print(f"\nRuntime summary: {json.dumps(runtime, ensure_ascii=False)}")
        print("\nDone.")
    finally:
        if tracemalloc.is_tracing():
            tracemalloc.stop()


if __name__ == "__main__":
    main()
