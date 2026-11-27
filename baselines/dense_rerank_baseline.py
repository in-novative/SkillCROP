#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Dense retrieval + cross-encoder reranking baseline.

Two stages:
  1. Dense (raw, no centering) retrieval of top-k candidates
     (shared test protocol from common.py).
  2. Qwen3-Reranker-0.6B scores each (query, top-d skill) pair with the
     official prompt template; the top-d block is reordered by score,
     the tail (d+1..top_k) keeps the original dense order.

Reranker: Qwen3-Reranker-0.6B — Qwen Team, "Qwen3 Technical Report"
(arXiv:2505.09388). Score = log_softmax([P(no), P(yes)])[1] at the
first token after the fixed suffix (official usage, left padding).

Canonical implementation for SkillRET (results/skillret_DenseRerank_*.json).
The SRA row in the main table comes from the earlier inline run
(results/DenseRerank_d50_l1024.json, R@10 86.42).
"""

import argparse
import json
import os
import time

import numpy as np

from common import add_protocol_args, evaluate_on_test, prepare_protocol
from calibration_pipeline import retrieve_topk

RERANK_INSTRUCTION = ("Given a user request, retrieve the skill that "
                      "can accomplish the request")

PREFIX = ('<|im_start|>system\nJudge whether the Document meets the '
          'requirements based on the Query and the Instruct provided. '
          'Note that the answer is Program or Skill. Please answer with '
          'only "yes" or "no".<|im_end|>\n<|im_start|>user\n')
SUFFIX = '<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n'


def rerank_pairs(model, tokenizer, query_texts, cand_texts, max_length,
                 batch_size, device):
    """Score pairs; returns np.array [n_pairs] of logit-based relevance."""
    import torch

    suffix_ids = tokenizer(SUFFIX, add_special_tokens=False).input_ids
    encoded = []
    for q, d in zip(query_texts, cand_texts):
        text = (f'{PREFIX}<Instruct>: {RERANK_INSTRUCTION}\n\n'
                f'<Query>: {q}\n\n<Document>: {d}')
        ids = tokenizer(text, add_special_tokens=False,
                        truncation=True,
                        max_length=max_length - len(suffix_ids)
                        ).input_ids + suffix_ids
        encoded.append(ids)

    max_len = max(len(x) for x in encoded)
    pad_id = tokenizer.pad_token_id
    input_ids = torch.full((len(encoded), max_len), pad_id, dtype=torch.long)
    attn = torch.zeros((len(encoded), max_len), dtype=torch.long)
    for i, ids in enumerate(encoded):          # left padding
        input_ids[i, max_len - len(ids):] = torch.tensor(ids)
        attn[i, max_len - len(ids):] = 1

    token_yes = tokenizer("yes", add_special_tokens=False).input_ids[0]
    token_no = tokenizer("no", add_special_tokens=False).input_ids[0]

    scores = np.zeros(len(encoded), dtype=np.float64)
    model.eval()
    with torch.no_grad():
        for s in range(0, len(encoded), batch_size):
            e = min(s + batch_size, len(encoded))
            batch = {k: v.to(device) for k, v in
                     [("input_ids", input_ids[s:e]),
                      ("attention_mask", attn[s:e])]}
            logits = model(**batch).logits[:, -1, :].float()
            scores[s:e] = (torch.nn.functional.log_softmax(
                torch.stack([logits[:, token_no], logits[:, token_yes]],
                            dim=-1), dim=-1)[:, 1]).cpu().numpy()
    return scores


def main():
    parser = argparse.ArgumentParser(
        description="Dense (raw) + cross-encoder rerank baseline",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    add_protocol_args(parser)
    parser.add_argument("--model-path", default="models/Qwen3-Reranker-0.6B")
    parser.add_argument("--rerank-depth", type=int, default=50,
                        help="Top-d candidates passed to the reranker")
    parser.add_argument("--max-length", type=int, default=1024)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--device", default=None,
                        help="cuda / cpu (default: auto)")
    parser.add_argument("--limit-queries", type=int, default=0,
                        help="Smoke test: evaluate only the first N test "
                             "queries (0 = all)")
    parser.add_argument("--output", default=None,
                        help="Output JSON path")
    args = parser.parse_args()

    print("=" * 78)
    print(f"Dense (raw) + rerank  (depth={args.rerank_depth}, "
          f"max_len={args.max_length})")
    print("=" * 78)
    P = prepare_protocol(args.emb_dir, n_clusters=args.n_clusters,
                         train_ratio=args.train_ratio, seed=args.seed,
                           split_file=getattr(args, "split_file", None))
    test_idx = P["test_idx"]
    if args.limit_queries:
        test_idx = test_idx[:args.limit_queries]
        P = dict(P, test_idx=test_idx)

    skill_emb, query_emb = P["skill_emb"], P["query_emb"]

    # ---- stage 1: raw dense retrieval ----
    t0 = time.time()
    dense = retrieve_topk(query_emb[test_idx], skill_emb, args.top_k)
    print(f"  stage-1 dense done in {time.time()-t0:.1f}s")

    # ---- texts ----
    skill_texts = json.load(open(os.path.join(args.emb_dir,
                                              "skill_texts.json")))
    query_meta = json.load(open(os.path.join(args.emb_dir,
                                             "query_meta.json")))
    q_texts = [query_meta[i]["question"] for i in test_idx]

    # ---- stage 2: rerank top-d ----
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    device = args.device or ("cuda" if torch.cuda.is_available() else "cpu")
    if not os.path.isdir(args.model_path):
        raise FileNotFoundError(f"reranker model not found: {args.model_path} "
                                f"(override with --model-path)")
    print(f"  loading reranker from {args.model_path} on {device} ...")
    tokenizer = AutoTokenizer.from_pretrained(args.model_path)
    model = AutoModelForCausalLM.from_pretrained(
        args.model_path, torch_dtype=torch.float16
        if device.startswith("cuda") else torch.float32).to(device)
    model.eval()

    n_q, d = len(test_idx), args.rerank_depth
    q_flat, c_flat = [], []
    for qi in range(n_q):
        for si in dense[qi, :d]:
            q_flat.append(q_texts[qi])
            c_flat.append(skill_texts[si])
    print(f"  scoring {len(q_flat)} pairs ...")
    t0 = time.time()
    sc = rerank_pairs(model, tokenizer, q_flat, c_flat,
                      args.max_length, args.batch_size, device)
    print(f"  rerank done in {time.time()-t0:.1f}s "
          f"({len(q_flat)/(time.time()-t0):.1f} pairs/s)")

    rankings = dense.copy()
    sc = sc.reshape(n_q, d)
    for qi in range(n_q):
        order = np.argsort(-sc[qi])
        rankings[qi, :d] = dense[qi, :d][order]

    config = {
        "method": "Dense (raw) + Qwen3-Reranker-0.6B",
        "model_path": args.model_path,
        "rerank_depth": d,
        "max_length": args.max_length,
        "batch_size": args.batch_size,
        "device": device,
        "instruction": RERANK_INSTRUCTION,
        "emb_dir": args.emb_dir,
        "n_clusters": args.n_clusters,
        "train_ratio": args.train_ratio,
        "seed": args.seed,
        "top_k": args.top_k,
        "n_skills": skill_emb.shape[0],
        "n_queries_eval": len(test_idx),
        "eval_queries": ("shared_test_subset" if not args.limit_queries
                         else f"first {len(test_idx)} test queries (smoke)"),
    }
    out = args.output or f"results/DenseRerank_d{d}_l{args.max_length}.json"
    evaluate_on_test(rankings, P,
                     f"Dense + rerank (d{d}_l{args.max_length}) [test subset]",
                     config, out)
    print("Done.")


if __name__ == "__main__":
    main()
