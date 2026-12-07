#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Export BGE dense embeddings for SRA-Bench (encoder-generalization exports).

Models (both local, sentence-transformers format, CLS pooling):
  base : BAAI/bge-base-en-v1.5  — Xiao et al., "C-Pack: Packaged Resources
         To Advance General Chinese Embedding", SIGIR 2024
         (arXiv:2309.07597). 768-dim, BERT 512-token hard limit.
         Queries are prefixed with the official retrieval instruction
         "Represent this sentence for searching relevant passages: ";
         skills are encoded WITHOUT instruction (paper usage).
  m3   : BAAI/bge-m3 — Chen et al., "M3-Embedding: Multi-Lingual,
         Multi-Functionality, Multi-Granularity Text Embeddings Through
         Self-Knowledge Distillation", Findings of ACL 2024
         (arXiv:2402.03216). 1024-dim dense, 8192-token context.
         No instruction prompt (M3 dense use is instruction-free).

Row order is bit-identical to embeddings_sra/ (the corpus/instances
loaders are imported from export_embeddings.py), so downstream scripts
can verify alignment and reuse the shared test protocol unchanged.

Truncation settings (defaults):
  base : skills 512 (BERT hard limit; long skill bodies truncated,
         same caveat as SPLADE/ColBERTv2) | queries 512
  m3   : skills 8192 (matches the reference Qwen3 export budget)
         | queries 1024 (matches reference)

Usage:
  python baselines/bge_export_embeddings.py --model base
  python baselines/bge_export_embeddings.py --model m3 --devices 0,1,2,3
  python baselines/bge_export_embeddings.py --model base --no-verify
  # SkillRet (native JSONL loaders, output embeddings_skillret_bge_<model>):
  python baselines/bge_export_embeddings.py --model base --benchmark skillret
  python baselines/bge_export_embeddings.py --model m3 --benchmark skillret
"""

import argparse
import json
import os

import numpy as np

# Reuse the reference export pipeline (single source of truth for data
# loading, multi-GPU encoding, verification).
from common import add_protocol_args  # noqa: F401  (also patches sys.path)
from scripts.export_skillret_embeddings import (
    SKILL_FIELDS as SR_SKILL_FIELDS,
    build_text as sr_build_text,
    load_qrels as sr_load_qrels,
    load_queries as sr_load_queries,
    load_skills as sr_load_skills,
)
from scripts.export_embeddings import (
    SKILL_FIELDS,
    analyze_token_lengths,
    build_text,
    detect_devices,
    encode_texts,
    load_corpus,
    load_instances,
    load_model,
    save_json,
    save_npy,
    verify_embeddings,
)

BGE_QUERY_INSTRUCTION = ("Represent this sentence for searching relevant "
                         "passages: ")

PRESETS = {
    "base": dict(
        model_path="models/bge-base-en-v1.5",
        skill_max_seq_length=512,
        query_max_seq_length=512,
        query_instruction=BGE_QUERY_INSTRUCTION,
        batch_size=64,
        output_dir="embeddings_bge_base",
        label="BAAI/bge-base-en-v1.5",
    ),
    "m3": dict(
        model_path="models/bge-m3",
        skill_max_seq_length=8192,
        query_max_seq_length=1024,
        query_instruction=None,
        batch_size=2,
        output_dir="embeddings_bge_m3",
        label="BAAI/bge-m3",
    ),
}


def filter_usable_gpus(device_ids, min_free_gb=10.0, verbose=True):
    """Drop GPUs with less than min_free_gb free memory (shared cluster)."""
    import torch

    usable = []
    for dev in device_ids:
        free, total = torch.cuda.mem_get_info(dev)
        free_gb = free / 1024 ** 3
        if free_gb >= min_free_gb:
            usable.append(dev)
        elif verbose:
            print(f"  [skip] GPU {dev}: only {free_gb:.1f} GB free "
                  f"(< {min_free_gb} GB)")
    return usable


def parse_args():
    parser = argparse.ArgumentParser(
        description="Export BGE (base / m3) dense embeddings for SRA-Bench",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    parser.add_argument("--model", choices=list(PRESETS.keys()), required=True,
                        help="Which BGE encoder to export")
    parser.add_argument("--model-path", default=None,
                        help="Override preset model path")
    parser.add_argument("--batch-size", type=int, default=None,
                        help="Override preset per-GPU encode batch size")
    parser.add_argument("--skill-max-seq-length", type=int, default=None,
                        help="Override preset skill truncation length")
    parser.add_argument("--query-max-seq-length", type=int, default=None,
                        help="Override preset query truncation length")
    parser.add_argument("--no-query-instruction", action="store_true",
                        help="Skip the retrieval instruction prefix "
                             "(base preset only; m3 has none anyway)")
    parser.add_argument("--benchmark", choices=["sra", "skillret"],
                        default="sra",
                        help="Which benchmark to export (skillret uses the "
                             "native JSONL loaders from "
                             "export_skillret_embeddings.py)")
    parser.add_argument("--split", default="test",
                        help="SkillRet split (test|train)")
    parser.add_argument("--data-root", default="skillret",
                        help="SkillRet data root")
    parser.add_argument("--corpus-path", default=None,
                        help="SRA corpus path "
                             "(default: sra-bench/corpus/corpus.json)")
    parser.add_argument("--instances-dir", default=None,
                        help="SRA instances dir "
                             "(default: sra-bench/instances)")
    parser.add_argument("--output-dir", default=None,
                        help="Override preset output dir")
    parser.add_argument("--devices", default="auto",
                        help="'auto' (visible GPUs with >=10GB free), "
                             "'cpu', or comma-separated IDs")
    parser.add_argument("--min-free-gb", type=float, default=10.0,
                        help="Free-memory threshold for auto GPU selection")
    parser.add_argument("--skip-token-analysis", action="store_true")
    parser.add_argument("--no-save-texts", action="store_true")
    parser.add_argument("--no-verify", action="store_true")
    return parser.parse_args()


def main():
    args = parse_args()
    preset = dict(PRESETS[args.model])  # copy before overrides
    if args.model_path:
        preset["model_path"] = args.model_path
    if args.batch_size:
        preset["batch_size"] = args.batch_size
    if args.skill_max_seq_length:
        preset["skill_max_seq_length"] = args.skill_max_seq_length
    if args.query_max_seq_length:
        preset["query_max_seq_length"] = args.query_max_seq_length
    if args.output_dir:
        preset["output_dir"] = args.output_dir
    elif args.benchmark == "skillret":
        preset["output_dir"] = f"embeddings_skillret_bge_{args.model}"
    corpus_path = args.corpus_path or "sra-bench/corpus/corpus.json"
    instances_dir = args.instances_dir or "sra-bench/instances"
    if args.no_query_instruction:
        preset["query_instruction"] = None

    # ---- devices ----
    device_ids, main_device = detect_devices(args.devices)
    if len(device_ids) > 1:
        device_ids = filter_usable_gpus(device_ids, args.min_free_gb)
        main_device = f"cuda:{device_ids[0]}" if device_ids else "cpu"

    print("=" * 70)
    print(f"BGE embedding export — {preset['label']}")
    print(f"  model_path:          {preset['model_path']}")
    print(f"  skill max_seq_len:   {preset['skill_max_seq_length']}")
    print(f"  query max_seq_len:   {preset['query_max_seq_length']}")
    inst_str = (repr(preset["query_instruction"])
                if preset["query_instruction"] else "(none)")
    print(f"  query instruction:   {inst_str}")
    print(f"  batch_size/gpu:      {preset['batch_size']}")
    print(f"  devices:             {device_ids if device_ids else 'cpu'}")
    print(f"  output_dir:          {preset['output_dir']}")
    print("=" * 70)

    os.makedirs(preset["output_dir"], exist_ok=True)

    # ---- data (loaders/order match the reference export of each benchmark) --
    if args.benchmark == "skillret":
        skills_path = os.path.join(args.data_root, "skills",
                                   f"{args.split}.jsonl")
        queries_path = os.path.join(args.data_root, "queries",
                                    f"{args.split}.jsonl")
        qrels_path = os.path.join(args.data_root, "qrels",
                                  f"{args.split}.jsonl")
        skills = sr_load_skills(skills_path)
        qrels = sr_load_qrels(qrels_path)
        queries = sr_load_queries(queries_path, qrels)
        skill_ids = [sk["skill_id"] for sk in skills]
        skill_texts = sr_build_text(skills, SR_SKILL_FIELDS)
        query_texts = [q["query"] for q in queries]
        instances = None
    else:
        skills = load_corpus(corpus_path)
        instances = load_instances(instances_dir, [
            "theoremqa", "logicbench", "toolqa", "medcalcbench",
            "champ", "bigcodebench"])
        skill_ids = [sk["skill_id"] for sk in skills]
        skill_texts = build_text(skills, SKILL_FIELDS)
        query_texts = [inst.get("question", "") for inst in instances]

    if preset["query_instruction"]:
        query_texts_enc = [preset["query_instruction"] + t for t in query_texts]
    else:
        query_texts_enc = query_texts

    # ---- model ----
    use_multi_gpu = len(device_ids) > 1
    load_device = "cpu" if use_multi_gpu else main_device
    model = load_model(preset["model_path"], device=load_device)
    emb_dim = model.get_sentence_embedding_dimension()

    if not args.skip_token_analysis:
        print("\n--- Token-length analysis ---")
        analyze_token_lengths(model, skill_texts, desc="skills")
        analyze_token_lengths(model, query_texts_enc, desc="queries (encoded)")

    # ---- encode ----
    # NOTE: is_query=False everywhere — the BGE instruction is applied as a
    # literal text prefix above, not via a ST prompt_name (these checkpoints
    # ship no ST prompts).
    print("\n--- Encoding skills (name + description + content) ---")
    skill_emb = encode_texts(
        model, preset["model_path"], skill_texts,
        max_seq_length=preset["skill_max_seq_length"],
        is_query=False, batch_size=preset["batch_size"],
        desc="skills", device_ids=device_ids)

    print("\n--- Encoding queries ---")
    query_emb = encode_texts(
        model, preset["model_path"], query_texts_enc,
        max_seq_length=preset["query_max_seq_length"],
        is_query=False, batch_size=preset["batch_size"],
        desc="queries", device_ids=device_ids)

    del model
    import gc
    gc.collect()

    # ---- metadata (identical schema to the reference export) ----
    if args.benchmark == "skillret":
        sid_to_domain = {sk["skill_id"]: (sk.get("domain", "") or "")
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
    else:
        query_meta = [{
            "dataset": inst.get("dataset", ""),
            "question": inst.get("question", ""),
            "skill_annotations": inst.get("skill_annotations", []),
        } for inst in instances]

    # ---- save ----
    out = preset["output_dir"]
    print(f"\n--- Saving to {out}/ ---")
    save_npy(skill_emb, os.path.join(out, "skill_embeddings.npy"))
    save_json(skill_ids, os.path.join(out, "skill_ids.json"))
    if not args.no_save_texts:
        save_json(skill_texts, os.path.join(out, "skill_texts.json"))
    save_npy(query_emb, os.path.join(out, "query_embeddings.npy"))
    save_json(query_meta, os.path.join(out, "query_meta.json"))

    save_json({
        "encoder": preset["label"],
        "model_path": preset["model_path"],
        "skill_fields": SKILL_FIELDS,
        "skill_max_seq_length": preset["skill_max_seq_length"],
        "query_max_seq_length": preset["query_max_seq_length"],
        "query_instruction": preset["query_instruction"],
        "encode_batch_size": preset["batch_size"],
        "normalize_embeddings": True,
        "benchmark": args.benchmark,
        "row_order": ("identical to embeddings_sra" if args.benchmark == "sra"
                      else f"identical to export_skillret_embeddings.py "
                           f"({args.split} split)"),
        "n_skills": len(skills),
        "n_queries": len(query_meta),
        "embedding_dim": int(emb_dim),
        "skill_embeddings_shape": list(skill_emb.shape),
        "query_embeddings_shape": list(query_emb.shape),
    }, os.path.join(out, "export_config.json"))

    # ---- verify ----
    if not args.no_verify:
        verify_embeddings(skill_emb, query_emb, skill_ids, query_meta)

    print(f"\nDone. All outputs in ./{out}/")


if __name__ == "__main__":
    main()
