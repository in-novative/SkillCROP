#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Shared evaluation protocol for baseline comparison methods.

Two supported protocols:

1. Canonical (recommended): pass ``split_file`` (e.g.
   ``splits/sra_canonical.json``, produced by canonical_sra.py /
   canonical_skillret.py). This is the SAME global stratified
   train/dev/test split used by the main canonical experiments:
   K-Means is fit on TRAIN queries only (strictly inductive) and test
   query IDs are fixed once and reused by every method.

2. Legacy (default, backward compatible): the old per-cluster
   RandomState(seed+c) split, which replicates the *legacy
   transductive* protocol of early calibration_pipeline.py runs.
   NOTE: this differs from the current inductive main path — results
   produced under the two protocols are NOT comparable.

Metric computation / table printing / JSON writing are imported from
calibration_pipeline.py directly (single source of truth).
"""

import os
import sys
import numpy as np

# Make the project root importable (baselines/ is a subdirectory)
_PARENT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _PARENT not in sys.path:
    sys.path.insert(0, _PARENT)

from calibration_pipeline import (  # noqa: E402
    _query_ids,
    apply_centering,
    build_gold_sets,
    cluster_queries,
    evaluate_retrieval,
    fit_query_clusters,
    load_embeddings,
    load_query_split,
    print_results_table,
    retrieve_topk,
    write_results_json,
)

__all__ = [
    "add_protocol_args", "prepare_protocol", "evaluate_on_test",
    "retrieve_topk", "evaluate_retrieval", "print_results_table",
    "write_results_json",
]


def protocol_split(cluster_labels, n_clusters, train_ratio, seed, min_train=3):
    """Per-cluster train/test split — replicates calibration_pipeline.py."""
    train_parts, test_parts = [], []
    for c in range(n_clusters):
        q_indices = np.where(cluster_labels == c)[0]
        Nc = len(q_indices)
        if Nc == 0:
            continue
        rng = np.random.RandomState(seed + c)
        perm = rng.permutation(Nc)
        n_train = max(min_train, int(Nc * train_ratio))
        n_train = min(n_train, Nc - 1)
        train_parts.append(q_indices[perm[:n_train]])
        test_parts.append(q_indices[perm[n_train:]])
    return np.concatenate(train_parts), np.concatenate(test_parts)


def prepare_protocol(emb_dir, n_clusters=6, train_ratio=0.5, seed=42,
                     min_train=3, verbose=True, split_file=None):
    """Load embeddings and build the shared train/test protocol.

    If ``split_file`` points to a canonical split manifest (JSON with
    ``train_indices``/``dev_indices``/``test_indices`` or their
    ``*_query_ids`` counterparts), the canonical inductive protocol is
    used: K-Means is fitted on TRAIN queries only and the manifest's
    test indices are returned. Otherwise the legacy per-cluster split
    is used (see module docstring).

    Returns dict with:
      skill_emb, query_emb   — raw embeddings (float32, L2-normalized)
      skill_ids, query_meta  — metadata
      gold_index_sets, ds_labels
      cluster_labels         — K-Means labels (same as calibration)
      train_idx, test_idx    — global query row-indices
      protocol               — "canonical" or "legacy"
    """
    skill_emb, query_emb, skill_ids, query_meta = load_embeddings(emb_dir)
    gold_index_sets, ds_labels = build_gold_sets(query_meta, skill_ids)

    if split_file:
        if not os.path.exists(split_file):
            raise FileNotFoundError(
                f"split file not found: {split_file} (generate it with "
                f"canonical_sra.py / canonical_skillret.py)")
        # Supports both explicit *_indices and *_query_ids manifest keys.
        split = load_query_split(split_file, _query_ids(query_meta))
        # Clustering must match the canonical protocol: fit on TRAIN only.
        skill_c, query_c = apply_centering(skill_emb, query_emb)
        cluster_labels, _ = fit_query_clusters(query_c, split["train"],
                                               n_clusters, seed)
        train_idx = split["train"]
        test_idx = split["test"]
        protocol_name = "canonical"
    else:
        # Clustering must match calibration_pipeline: center by skill mean first
        skill_c, query_c = apply_centering(skill_emb, query_emb)
        cluster_labels = cluster_queries(query_c, n_clusters, seed)

        train_idx, test_idx = protocol_split(
            cluster_labels, n_clusters, train_ratio, seed, min_train)
        protocol_name = "legacy"

    if verbose:
        print(f"\n  protocol ({protocol_name}): train={len(train_idx)}, "
              f"test={len(test_idx)} queries "
              f"(K={n_clusters}, seed={seed})")

    return {
        "skill_emb": skill_emb,
        "query_emb": query_emb,
        "skill_ids": skill_ids,
        "query_meta": query_meta,
        "gold_index_sets": gold_index_sets,
        "ds_labels": ds_labels,
        "cluster_labels": cluster_labels,
        "train_idx": train_idx,
        "test_idx": test_idx,
        "protocol": protocol_name,
    }


def evaluate_on_test(rankings, protocol, title, config, out_path=None):
    """Evaluate rankings on the shared test subset; print table; save JSON."""
    test_idx = protocol["test_idx"]
    assert rankings.shape[0] == len(test_idx), \
        f"rankings rows ({rankings.shape[0]}) != n_test ({len(test_idx)})"
    test_gold = [protocol["gold_index_sets"][i] for i in test_idx]
    test_ds = [protocol["ds_labels"][i] for i in test_idx]
    results = evaluate_retrieval(rankings, test_gold, test_ds)
    print_results_table(results, title=title)
    if out_path:
        os.makedirs(os.path.dirname(out_path) if os.path.dirname(out_path)
                    else ".", exist_ok=True)
        write_results_json(results, config, out_path)
    return results


def add_protocol_args(parser):
    """Common CLI args shared by all baselines.

    ``--split-file`` selects the canonical protocol (same global
    stratified split as the main canonical experiments); without it the
    legacy per-cluster split is used for backward compatibility.
    """
    parser.add_argument("--emb-dir", default="embeddings_sra",
                        help="Directory containing exported embeddings")
    parser.add_argument("--split-file", default=None,
                        help="Canonical split manifest (e.g. "
                             "splits/sra_canonical.json). When given, the "
                             "canonical inductive protocol is used and "
                             "results are comparable with canonical_sra.py")
    parser.add_argument("--n-clusters", type=int, default=6,
                        help="K-Means clusters used ONLY to define the "
                             "shared train/test split")
    parser.add_argument("--train-ratio", type=float, default=0.5,
                        help="Fraction of train queries per cluster "
                             "(legacy protocol only)")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--top-k", type=int, default=1000,
                        help="Top-K retrieval depth")
    return parser
