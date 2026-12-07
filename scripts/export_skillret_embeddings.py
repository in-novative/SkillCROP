#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Export query and skill embeddings for SkillRet (ThakiCloud/SKILLRET).

Adapted from export_skillreason_embeddings.py. Data loading is rewritten for
SkillRet's native JSONL layout (skillret/):
  - skills:  {id, name, namespace, description, ..., domain, body, skill_md}
  - queries: {id, original_id, query, skill_ids, skill_names, k, generator_model}
  - qrels:   {query_id, skill_id, relevance}   (BEIR triple format)

Output layout matches export_embeddings.py so downstream tools
(e.g. calibration_pipeline.py) work unchanged:
  skill_embeddings.npy / skill_ids.json / skill_texts.json
  query_embeddings.npy / query_meta.json / export_config.json

Field mapping applied:
  skill   id              -> skill_id
  skill   body            -> content  (encoded as name + description + body;
                            body == skill_md for all rows, verified)
  query   id              -> query_id
  query   query           -> question
  qrels   (query_id, skill_id, relevance>0) -> skill_annotations
          (falls back to embedded query.skill_ids if qrels file absent;
           verified identical to qrels on the test split)
  domain  skill.domain of the first gold skill -> dataset
          (SkillRet queries carry no domain label themselves; test corpus
           has 10 domains, e.g. developer_tools / ai_agents / ...)

Usage:
  # multi-GPU (all visible GPUs, 8192 tokens, batch=2 per GPU)
  python scripts/export_skillret_embeddings.py --devices auto \
      --skill-max-seq-length 8192 --encode-batch-size 2

  # test split is default; train split (10,123 skills / 63,259 queries):
  python scripts/export_skillret_embeddings.py --split train \
      --output-dir embeddings_skillret_train

  # CPU-only smoke test on a small subset
  python scripts/export_skillret_embeddings.py --devices cpu \
      --limit-skills 200 --limit-queries 50 --skill-max-seq-length 512
"""

import argparse
import json
import os
import time
from collections import defaultdict

import numpy as np

# ============================================================
# Defaults
# ============================================================
DEFAULT_MODEL_PATH = "models/Qwen3-Embedding-0.6B"
DEFAULT_DATA_ROOT = "skillret"
# NOTE: SkillRet uses "body" for skill content (verified body == skill_md)
SKILL_FIELDS = ["name", "description", "body"]


# ============================================================
# Data loading (native JSONL format)
# ============================================================
def iter_jsonl(path):
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                yield json.loads(line)


def load_skills(skills_path, limit=0):
    """Load skills from JSONL, normalizing 'id' -> 'skill_id'."""
    print(f"Loading skills from {skills_path} ...")
    t0 = time.time()
    skills = []
    for i, row in enumerate(iter_jsonl(skills_path)):
        if limit and i >= limit:
            break
        if "id" not in row:
            raise ValueError(f"{skills_path} line {i+1} missing 'id'")
        if not row.get("body"):
            raise ValueError(f"{skills_path} line {i+1} has empty 'body'")
        row["skill_id"] = str(row["id"])
        skills.append(row)
    print(f"  loaded {len(skills)} skills in {time.time()-t0:.1f}s")
    return skills


def load_qrels(qrels_path):
    """Load BEIR-style qrels. Returns {query_id: [skill_id, ...]} for
    relevance > 0, or None if the file does not exist."""
    if not (qrels_path and os.path.exists(qrels_path)):
        return None
    qrels = defaultdict(list)
    n = 0
    for row in iter_jsonl(qrels_path):
        n += 1
        if row.get("relevance", 1) > 0:
            qrels[str(row["query_id"])].append(str(row["skill_id"]))
    print(f"  loaded qrels: {n} rows, {len(qrels)} queries with positives")
    return dict(qrels)


def load_queries(queries_path, qrels, limit=0):
    """Load queries from JSONL. Gold ids come from qrels if provided,
    otherwise from the embedded 'skill_ids' field."""
    print(f"Loading queries from {queries_path} ...")
    t0 = time.time()
    queries = []
    n_qrels_gold = 0
    for i, row in enumerate(iter_jsonl(queries_path)):
        if limit and i >= limit:
            break
        if "id" not in row or "query" not in row:
            raise ValueError(
                f"{queries_path} line {i+1} missing 'id' or 'query'")
        qid = str(row["id"])
        row["query_id"] = qid
        if qrels is not None:
            row["positive_ids"] = qrels.get(qid, [])
            n_qrels_gold += len(row["positive_ids"])
        else:
            row["positive_ids"] = [str(s) for s in row.get("skill_ids", [])]
        queries.append(row)
    src = "qrels" if qrels is not None else "embedded skill_ids"
    print(f"  loaded {len(queries)} queries in {time.time()-t0:.1f}s "
          f"(gold source: {src}, {n_qrels_gold} gold pairs)")
    return queries


def build_text(skills, fields):
    """Build text strings from specified skill fields."""
    out = []
    for sk in skills:
        text = "\n".join(str(sk.get(fld, "") or "") for fld in fields)
        out.append(text.strip())
    return out


# ============================================================
# Model loading & encoding
# ============================================================
def load_model(model_path, device=None):
    """Load Qwen3-Embedding via sentence-transformers."""
    import torch
    from sentence_transformers import SentenceTransformer

    print(f"Loading model from {model_path} ...")
    t0 = time.time()
    model = SentenceTransformer(model_path, trust_remote_code=True)

    if device is None:
        device = "cuda" if torch.cuda.is_available() else "cpu"
    model = model.to(device)

    dim = model.get_sentence_embedding_dimension()
    elapsed = time.time() - t0
    print(f"  loaded in {elapsed:.1f}s | emb_dim={dim} | device={device}")
    return model


def _encode_single_gpu(model, texts, max_seq_length, is_query=False,
                       batch_size=8, desc=""):
    """Encode texts on a single device using the model in this process.

    Returns np.float32 array [N, D], L2-normalized.
    """
    import torch

    model.max_seq_length = max_seq_length
    print(f"  [{desc}] max_seq_length={model.max_seq_length} | "
          f"n_texts={len(texts)} | batch_size={batch_size} | "
          f"is_query={is_query}")

    prompt_name = "query" if is_query else None
    kwargs = dict(
        batch_size=batch_size,
        normalize_embeddings=True,
        show_progress_bar=True,
        convert_to_numpy=True,
    )
    if prompt_name:
        kwargs["prompt_name"] = prompt_name

    t0 = time.time()
    try:
        emb = model.encode(texts, **kwargs)
    except (ValueError, TypeError, KeyError) as e:
        print(f"  [warn] encode with prompt_name failed ({e}), "
              f"retrying without prompt")
        kwargs.pop("prompt_name", None)
        emb = model.encode(texts, **kwargs)

    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    emb = emb.astype(np.float32)
    print(f"  [{desc}] done in {time.time()-t0:.1f}s | shape={emb.shape}")
    return emb


def _gpu_encode_worker(device_id, model_path, texts_chunk,
                       max_seq_length, batch_size, is_query,
                       rank, result_queue):
    """Worker process: load model on GPU <device_id> and encode texts_chunk.

    Uses CUDA_VISIBLE_DEVICES so each worker sees exactly one GPU as cuda:0.
    Must be at module level for multiprocessing spawn context.
    """
    import os
    os.environ["CUDA_VISIBLE_DEVICES"] = str(device_id)
    import torch
    from sentence_transformers import SentenceTransformer

    t0 = time.time()
    model = SentenceTransformer(model_path, device="cuda",
                                trust_remote_code=True)
    model.max_seq_length = max_seq_length

    kwargs = dict(
        batch_size=batch_size,
        normalize_embeddings=True,
        show_progress_bar=False,
        convert_to_numpy=True,
    )
    if is_query:
        kwargs["prompt_name"] = "query"

    try:
        emb = model.encode(texts_chunk, **kwargs)
    except (ValueError, TypeError, KeyError):
        kwargs.pop("prompt_name", None)
        emb = model.encode(texts_chunk, **kwargs)

    emb = emb.astype(np.float32)
    elapsed = time.time() - t0
    result_queue.put((rank, emb, elapsed, len(texts_chunk)))

    del model
    torch.cuda.empty_cache()


def _encode_multi_gpu(model_path, device_ids, texts, max_seq_length,
                      is_query, batch_size, desc):
    """Encode texts across multiple GPUs using multiprocessing.

    Splits texts into contiguous chunks (one per GPU), spawns a worker
    process per GPU, and assembles results in order.

    Returns np.float32 array [N, D], L2-normalized.
    """
    import multiprocessing as mp

    n_gpus = len(device_ids)
    n = len(texts)
    print(f"  [{desc}] multi-GPU: {n} texts on {n_gpus} GPUs "
          f"(ids={device_ids}) | max_seq_length={max_seq_length} | "
          f"batch_size={batch_size}/gpu")

    # Split into contiguous chunks
    bounds = np.linspace(0, n, n_gpus + 1, dtype=int)

    ctx = mp.get_context("spawn")
    result_queue = ctx.Queue()
    processes = []

    t0 = time.time()
    for rank, device_id in enumerate(device_ids):
        start, end = int(bounds[rank]), int(bounds[rank + 1])
        if start >= end:
            continue
        chunk = texts[start:end]
        p = ctx.Process(
            target=_gpu_encode_worker,
            args=(device_id, model_path, chunk,
                  max_seq_length, batch_size, is_query,
                  rank, result_queue),
        )
        p.start()
        print(f"    GPU {device_id} (rank {rank}): chunk [{start}:{end}], "
              f"n={len(chunk)}")
        processes.append(p)

    # Collect results in rank order
    results = {}
    for _ in processes:
        rank, emb, elapsed, n_chunk = result_queue.get()
        results[rank] = emb
        print(f"    rank {rank}: done in {elapsed:.1f}s "
              f"({n_chunk} texts -> {emb.shape})")

    for p in processes:
        p.join()

    for p in processes:
        if p.exitcode != 0:
            raise RuntimeError(
                f"Worker exited with code {p.exitcode}")

    total_elapsed = time.time() - t0
    all_emb = np.vstack([results[r] for r in sorted(results.keys())])
    print(f"  [{desc}] multi-GPU done in {total_elapsed:.1f}s "
          f"(wall-clock) | shape={all_emb.shape}")
    return all_emb


def encode_texts(model, model_path, texts, max_seq_length, is_query=False,
                 batch_size=8, desc="", device_ids=None):
    """Encode texts, dispatching to single-GPU or multi-GPU path."""
    if device_ids and len(device_ids) > 1:
        return _encode_multi_gpu(model_path, device_ids, texts,
                                 max_seq_length, is_query,
                                 batch_size, desc)
    return _encode_single_gpu(model, texts, max_seq_length,
                              is_query, batch_size, desc)


# ============================================================
# Token-length analysis
# ============================================================
def analyze_token_lengths(model, texts, desc="texts", sample_size=1000):
    """Tokenize a sample and print length distribution."""
    tokenizer = (model.tokenizer if hasattr(model, "tokenizer")
                 else model[0].tokenizer)

    n = len(texts)
    rng = np.random.RandomState(42)
    if n > sample_size:
        idx = rng.choice(n, sample_size, replace=False)
        sample = [texts[i] for i in idx]
    else:
        sample = texts

    tok_lens = []
    for t in sample:
        tokens = tokenizer(t, truncation=False, add_special_tokens=True)
        tok_lens.append(len(tokens["input_ids"]))

    tok_lens = np.array(tok_lens)
    print(f"\n  [{desc}] token length (sampled {len(tok_lens)}/{n}):")
    print(f"    mean={tok_lens.mean():.0f}  median={np.median(tok_lens):.0f}  "
          f"min={tok_lens.min()}  max={tok_lens.max()}")
    pcts = "  ".join(f"p{p}={np.percentile(tok_lens, p):.0f}"
                     for p in [75, 90, 95, 99])
    print(f"    {pcts}")
    return tok_lens


# ============================================================
# Save helpers
# ============================================================
def save_npy(array, path):
    np.save(path, array)
    print(f"  saved {path}  shape={array.shape} dtype={array.dtype}")


def save_json(obj, path):
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, ensure_ascii=False)
    print(f"  saved {path}")


# ============================================================
# Verification
# ============================================================
def verify_embeddings(skill_emb, query_emb, skill_ids, query_meta):
    """Run sanity checks on exported embeddings."""
    print("\n" + "=" * 60)
    print("Verification")
    print("=" * 60)

    # 1. Shape alignment
    assert skill_emb.shape[0] == len(skill_ids), \
        f"skill emb ({skill_emb.shape[0]}) != ids ({len(skill_ids)})"
    assert query_emb.shape[0] == len(query_meta), \
        f"query emb ({query_emb.shape[0]}) != meta ({len(query_meta)})"
    assert skill_emb.shape[1] == query_emb.shape[1], \
        f"dim mismatch: skill={skill_emb.shape[1]} query={query_emb.shape[1]}"
    print(f"  [OK] shapes: skills={skill_emb.shape}, queries={query_emb.shape}")

    # 2. NaN / Inf check
    assert not np.any(np.isnan(skill_emb)), "NaN in skill embeddings!"
    assert not np.any(np.isnan(query_emb)), "NaN in query embeddings!"
    assert not np.any(np.isinf(skill_emb)), "Inf in skill embeddings!"
    assert not np.any(np.isinf(query_emb)), "Inf in query embeddings!"
    print("  [OK] no NaN/Inf")

    # 3. L2 normalization check
    sk_norms = np.linalg.norm(skill_emb, axis=1)
    q_norms = np.linalg.norm(query_emb, axis=1)
    print(f"  skill L2 norms: min={sk_norms.min():.6f} "
          f"max={sk_norms.max():.6f}")
    print(f"  query L2 norms: min={q_norms.min():.6f} "
          f"max={q_norms.max():.6f}")

    # 4. Gold skill retrieval (full, not sampled)
    sid_to_idx = {sid: i for i, sid in enumerate(skill_ids)}

    print("\n  Computing full similarity matrix for gold-rank check ...")
    sims_all = query_emb @ skill_emb.T  # [Q, N]

    # Metric variants (consistent with SRA-Bench export script):
    #   hit-rate:  ANY gold in top-k  -> 1.0, else 0.0
    #   recall:    |gold ∩ top-k| / |gold|  per query
    #   per-pair:  each (query, gold) pair counted independently
    ks = [1, 3, 5, 10, 20, 50]
    gold_missing = 0
    gold_total = 0

    ds_hit = defaultdict(lambda: defaultdict(list))
    ds_recall = defaultdict(lambda: defaultdict(list))
    ds_ranks = defaultdict(list)
    all_hit = defaultdict(list)
    all_recall = defaultdict(list)

    for qi, meta in enumerate(query_meta):
        gold = meta.get("skill_annotations", [])
        ds = meta.get("dataset", "")
        sims = sims_all[qi]
        order = np.argsort(-sims)

        valid_gold = [g for g in gold if g in sid_to_idx]
        for g in gold:
            gold_total += 1
            if g not in sid_to_idx:
                gold_missing += 1

        if not valid_gold:
            continue

        for k in ks:
            topk_sids = set(skill_ids[order[i]]
                            for i in range(min(k, len(order))))
            hits = sum(1 for g in valid_gold if g in topk_sids)
            ds_hit[ds][k].append(1.0 if hits > 0 else 0.0)
            ds_recall[ds][k].append(hits / len(valid_gold))
            all_hit[k].append(1.0 if hits > 0 else 0.0)
            all_recall[k].append(hits / len(valid_gold))

        # per-pair ranks
        for g_sid in valid_gold:
            g_idx = sid_to_idx[g_sid]
            g_sim = sims[g_idx]
            rank = int(np.sum(sims > g_sim)) + 1
            ds_ranks[ds].append(rank)

    print(f"  gold annotations: {gold_total} total, "
          f"{gold_missing} missing in corpus")

    # Overall metrics
    print(f"\n  Overall retrieval ({len(all_hit[10])} queries):")
    print(f"    {'K':<6s} {'hit-rate':>10s} {'recall':>10s}")
    for k in ks:
        print(f"    R@{k:<3d} {np.mean(all_hit[k])*100:>9.2f}% "
              f"{np.mean(all_recall[k])*100:>9.2f}%")

    # Per-domain breakdown (R@10)
    print(f"\n  Per-domain R@10:")
    print(f"    {'domain':<16s} {'hit-rate':>10s} {'recall':>10s} "
          f"{'per-pair':>10s} {'n_q':>6s} {'n_gold':>7s}")
    for ds in sorted(ds_hit.keys()):
        hr = np.mean(ds_hit[ds][10]) * 100
        rc = np.mean(ds_recall[ds][10]) * 100
        dr = np.mean(np.array(ds_ranks[ds]) <= 10) * 100
        print(f"    {ds:<16s} {hr:>9.2f}% {rc:>9.2f}% {dr:>9.2f}% "
              f"{len(ds_hit[ds][10]):>6d} {len(ds_ranks[ds]):>7d}")

    print("\n" + "=" * 60)


# ============================================================
# Main
# ============================================================
def parse_args():
    parser = argparse.ArgumentParser(
        description="Export skill & query embeddings for SkillRet",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--model-path", default=DEFAULT_MODEL_PATH,
                        help="Path to Qwen3-Embedding model")
    parser.add_argument("--skill-max-seq-length", type=int, default=8192,
                        help="Max tokens for skill (document) encoding")
    parser.add_argument("--query-max-seq-length", type=int, default=1024,
                        help="Max tokens for query encoding (SkillRet test "
                             "queries avg ~1.1k chars, p99 ~2.4k chars)")
    parser.add_argument("--encode-batch-size", type=int, default=8,
                        help="Batch size for encoding")
    parser.add_argument("--data-root", default=DEFAULT_DATA_ROOT,
                        help="Local SkillRet data root (from download_skillret.py)")
    parser.add_argument("--split", default="test", choices=["test", "train"],
                        help="SkillRet split to export")
    parser.add_argument("--skills-path", default=None,
                        help="Path to skills JSONL (default: "
                             "<data-root>/skills/<split>.jsonl)")
    parser.add_argument("--queries-path", default=None,
                        help="Path to queries JSONL (default: "
                             "<data-root>/queries/<split>.jsonl)")
    parser.add_argument("--qrels-path", default=None,
                        help="Path to qrels JSONL (default: "
                             "<data-root>/qrels/<split>.jsonl); pass 'none' "
                             "to use embedded query.skill_ids as gold")
    parser.add_argument("--output-dir", default=None,
                        help="Output directory (default: embeddings_skillret "
                             "for test, embeddings_skillret_train for train)")
    parser.add_argument("--devices", default="auto",
                        help="GPU devices: 'auto' (all visible GPUs), "
                             "'cpu', or comma-separated IDs like '0,1,2,3'")
    parser.add_argument("--limit-skills", type=int, default=0,
                        help="Load only first N skills (0 = all; "
                             "debug/smoke-test only)")
    parser.add_argument("--limit-queries", type=int, default=0,
                        help="Load only first N queries (0 = all; "
                             "debug/smoke-test only)")
    parser.add_argument("--skip-token-analysis", action="store_true",
                        help="Skip token-length analysis before encoding")
    parser.add_argument("--no-save-texts", action="store_true",
                        help="Skip saving skill_texts.json (saves disk space)")
    parser.add_argument("--no-verify", action="store_true",
                        help="Skip verification step")
    return parser.parse_args()


def detect_devices(devices_arg):
    """Parse --devices argument into a list of GPU IDs (or empty for CPU)."""
    import torch

    if devices_arg.lower() == "cpu":
        return [], "cpu"

    if devices_arg.lower() == "auto":
        if torch.cuda.is_available():
            n = torch.cuda.device_count()
            return list(range(n)), "cuda:0"
        return [], "cpu"

    ids = [int(d.strip()) for d in devices_arg.split(",")]
    return ids, f"cuda:{ids[0]}"


def main():
    args = parse_args()

    # Resolve default paths from split
    skills_path = args.skills_path or os.path.join(
        args.data_root, "skills", f"{args.split}.jsonl")
    queries_path = args.queries_path or os.path.join(
        args.data_root, "queries", f"{args.split}.jsonl")
    qrels_path = args.qrels_path
    if qrels_path is None:
        qrels_path = os.path.join(
            args.data_root, "qrels", f"{args.split}.jsonl")
    elif qrels_path.lower() == "none":
        qrels_path = None
    output_dir = args.output_dir or (
        "embeddings_skillret" if args.split == "test"
        else f"embeddings_skillret_{args.split}")

    # ---- detect devices ----
    device_ids, main_device = detect_devices(args.devices)
    use_multi_gpu = len(device_ids) > 1

    print("=" * 60)
    print("Export Embeddings for SkillRet")
    print(f"  split:             {args.split}")
    print(f"  model:             {args.model_path}")
    print(f"  skill max_seq_len: {args.skill_max_seq_length}")
    print(f"  query max_seq_len: {args.query_max_seq_length}")
    print(f"  batch_size:        {args.encode_batch_size}")
    print(f"  devices:           {device_ids if device_ids else 'cpu'}")
    print(f"  multi-GPU:         {use_multi_gpu}")
    print(f"  skills_path:       {skills_path}")
    print(f"  queries_path:      {queries_path}")
    print(f"  qrels_path:        {qrels_path}")
    print(f"  output_dir:        {output_dir}")
    print("=" * 60)

    os.makedirs(output_dir, exist_ok=True)

    # ---- load data ----
    skills = load_skills(skills_path, limit=args.limit_skills)
    qrels = load_qrels(qrels_path)
    queries = load_queries(queries_path, qrels, limit=args.limit_queries)

    # ---- duplicate skill_id check ----
    skill_ids = [sk["skill_id"] for sk in skills]
    dup = len(skill_ids) - len(set(skill_ids))
    if dup:
        raise ValueError(f"{dup} duplicate skill_id values in corpus")
    print(f"  [OK] {len(skill_ids)} unique skill ids")

    skill_texts = build_text(skills, SKILL_FIELDS)
    query_texts = [q["query"] for q in queries]

    # ---- load model ----
    load_device = "cpu" if use_multi_gpu else main_device
    model = load_model(args.model_path, device=load_device)
    emb_dim = model.get_sentence_embedding_dimension()

    # ---- token-length analysis ----
    if not args.skip_token_analysis:
        print("\n--- Token-length analysis ---")
        analyze_token_lengths(model, skill_texts, desc="skills")
        analyze_token_lengths(model, query_texts, desc="queries")

    # ---- encode skills ----
    print("\n--- Encoding skills (name + description + body) ---")
    skill_emb = encode_texts(
        model, args.model_path, skill_texts,
        max_seq_length=args.skill_max_seq_length,
        is_query=False,
        batch_size=args.encode_batch_size,
        desc="skills",
        device_ids=device_ids,
    )

    # ---- encode queries ----
    print("\n--- Encoding queries ---")
    query_emb = encode_texts(
        model, args.model_path, query_texts,
        max_seq_length=args.query_max_seq_length,
        is_query=True,
        batch_size=args.encode_batch_size,
        desc="queries",
        device_ids=device_ids,
    )

    # Free model memory (especially CPU model in multi-GPU mode)
    del model
    import gc
    gc.collect()

    # ---- build query metadata (field mapping to SRA-Bench schema) ----
    # 'dataset' <- domain of the first gold skill present in the corpus
    # (SkillRet queries carry no domain label themselves)
    sid_to_domain = {sk["skill_id"]: sk.get("domain", "") or ""
                     for sk in skills}
    sid_set = set(skill_ids)
    query_meta = []
    for q in queries:
        gold = q.get("positive_ids", [])
        first_gold = next((g for g in gold if g in sid_set), None)
        domain = sid_to_domain.get(first_gold, "") if first_gold else ""
        query_meta.append({
            "query_id": str(q["query_id"]),
            "dataset": domain,
            "domain": domain,
            "generator_model": q.get("generator_model", ""),
            "question": q["query"],
            "skill_annotations": gold,
        })

    # ---- save ----
    print("\n--- Saving to {} ---".format(output_dir))
    save_npy(skill_emb, os.path.join(output_dir, "skill_embeddings.npy"))
    save_json(skill_ids, os.path.join(output_dir, "skill_ids.json"))
    if not args.no_save_texts:
        save_json(skill_texts, os.path.join(output_dir, "skill_texts.json"))

    save_npy(query_emb, os.path.join(output_dir, "query_embeddings.npy"))
    save_json(query_meta, os.path.join(output_dir, "query_meta.json"))

    # ---- config for reproducibility ----
    config = {
        "benchmark": "SkillRet",
        "split": args.split,
        "model_path": args.model_path,
        "skill_fields": SKILL_FIELDS,
        "skill_max_seq_length": args.skill_max_seq_length,
        "query_max_seq_length": args.query_max_seq_length,
        "encode_batch_size": args.encode_batch_size,
        "normalize_embeddings": True,
        "query_prompt_name": "query",
        "skills_path": skills_path,
        "queries_path": queries_path,
        "qrels_path": qrels_path,
        "limit_skills": args.limit_skills,
        "limit_queries": args.limit_queries,
        "n_skills": len(skills),
        "n_queries": len(queries),
        "embedding_dim": int(emb_dim),
        "skill_embeddings_shape": list(skill_emb.shape),
        "query_embeddings_shape": list(query_emb.shape),
    }
    save_json(config, os.path.join(output_dir, "export_config.json"))

    # ---- verify ----
    if not args.no_verify:
        verify_embeddings(skill_emb, query_emb, skill_ids, query_meta)

    print(f"\nDone. All outputs in ./{output_dir}/")


if __name__ == "__main__":
    main()
