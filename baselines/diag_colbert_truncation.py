#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Diagnostic: does doc_maxlen drive ColBERTv2's weakness on toolqa?

30 toolqa test queries, each scored against gold + 2000 fixed distractors,
at doc_maxlen 180 (ColBERT default) vs 512 (BERT limit).
"""
import sys, os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import argparse
import json
import numpy as np

from common import prepare_protocol
from colbert_baseline import ColBERTOnCPU, D_TOKEN_ID, Q_TOKEN_ID, maxsim_topk

parser = argparse.ArgumentParser()
parser.add_argument("--emb-dir", default=os.path.join(
    os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
    "embeddings_sra"))
parser.add_argument("--model-path", default="models/colbertv2.0")
parser.add_argument("--threads", type=int, default=104)
args = parser.parse_args()

if not os.path.isdir(args.model_path):
    raise FileNotFoundError(
        f"ColBERT model not found: {args.model_path} "
        f"(override with --model-path)")

protocol = prepare_protocol(args.emb_dir, 6, 0.5, 42, verbose=False)
texts = json.load(open(os.path.join(args.emb_dir, "skill_texts.json")))
test_idx = protocol["test_idx"]

toolqa_rows = [i for i, ti in enumerate(test_idx)
               if protocol["ds_labels"][ti] == "toolqa"][:30]
queries = [protocol["query_meta"][test_idx[i]]["question"] for i in toolqa_rows]
golds = [list(protocol["gold_index_sets"][test_idx[i]])[0] for i in toolqa_rows]

rng = np.random.RandomState(0)
distract = rng.choice(len(texts), 2000, replace=False)
doc_ids = np.array(sorted(set(distract.tolist()) | set(golds)))
pos_of_gold = {g: p for p, g in enumerate(doc_ids.tolist())}

enc = ColBERTOnCPU(args.model_path, threads=args.threads)
qe, ql = enc.encode(queries, Q_TOKEN_ID, 32, 256, mask_pad=True, desc="q")

for maxlen in (180, 512):
    de, dl = enc.encode([texts[i] for i in doc_ids], D_TOKEN_ID, maxlen, 64,
                        mask_pad=False, desc=f"docs@{maxlen}")
    rk = maxsim_topk(qe, ql, de, dl, len(doc_ids), block_tokens=2_000_000)
    ranks = [int(np.where(rk[qi] == pos_of_gold[g])[0][0]) + 1
             for qi, g in enumerate(golds)]
    ranks = np.array(ranks)
    print(f"\n=== doc_maxlen={maxlen} (n_docs={len(doc_ids)}) ===")
    print(f"  gold rank: median={np.median(ranks):.0f}  "
          f"R@10={np.mean(ranks<=10)*100:.1f}%  "
          f"R@50={np.mean(ranks<=50)*100:.1f}%  "
          f"R@100={np.mean(ranks<=100)*100:.1f}%")
