#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
ColBERTv2 baseline — hand-written inference (no colbert-ai dependency).

Checkpoint: Stanford colbert-150000 (HF port). Architecture = BERT-base +
linear 768->128 (no bias). Query/doc markers are vocab ids 1 ([Q]) and
2 ([D]), matching the original ColBERT tokenizer convention.

Scoring (MaxSim):  score(q, d) = Σ_{i∈q} max_{j∈d} <q_i, d_j>,  vectors L2-
normalized. Queries padded to --query-maxlen (32) with [MASK] augmentation
tokens, as in ColBERT. Docs truncated to --doc-maxlen (180).

  NOTE: skills average ~1300 wordpiece tokens, so 80%+ of each skill is
  discarded at doc_maxlen=180 — an inherent limitation of ColBERT-style
  late interaction on long documents; reported as-is.

Runs on CPU (208 cores) in ~15-25 min for the full corpus.

Usage:
  python baselines/colbert_baseline.py
  python baselines/colbert_baseline.py --doc-maxlen 300
"""

import argparse
import os
import time

import numpy as np
import torch

from common import add_protocol_args, evaluate_on_test, prepare_protocol

MODEL_PATH = "models/colbertv2.0"
Q_TOKEN_ID = 1    # [Q]  (vocab id 1 in the ColBERT tokenizer)
D_TOKEN_ID = 2    # [D]  (vocab id 2)
MASK_ID = 103     # [MASK]


class ColBERTOnCPU:
    """Minimal ColBERTv2 encoder: BERT + linear, token-level embeddings."""

    def __init__(self, model_path, threads=104):
        torch.set_num_threads(threads)
        from transformers import AutoModel, AutoTokenizer
        from safetensors.torch import load_file

        self.tok = AutoTokenizer.from_pretrained(model_path)
        self.bert = AutoModel.from_pretrained(model_path)
        state = load_file(os.path.join(model_path, "model.safetensors"))
        lw = state["linear.weight"]                     # [128, 768]
        self.linear = torch.nn.Linear(lw.shape[1], lw.shape[0], bias=False)
        self.linear.weight.data = lw
        self.bert.eval()
        self.linear.eval()
        self.dim = lw.shape[0]

    @torch.no_grad()
    def encode(self, texts, marker_id, maxlen, batch_size, mask_pad=False,
               desc=""):
        """Encode texts -> (embeds [T, dim] fp32 L2-normalized, lengths [N]).

        mask_pad=True (queries): pad with [MASK] to maxlen, keep all tokens.
        mask_pad=False (docs): truncate, keep only real tokens.
        """
        chunks, lengths = [], []
        t0 = time.time()
        n = len(texts)
        for start in range(0, n, batch_size):
            batch = texts[start:start + batch_size]
            input_ids, attn = [], []
            for t in batch:
                ids = self.tok(t, add_special_tokens=False)["input_ids"]
                ids = [marker_id] + ids[: maxlen - 1]
                if mask_pad:                       # query: pad with [MASK]
                    ids = ids + [MASK_ID] * (maxlen - len(ids))
                    attn.append([1] * maxlen)
                else:                              # doc: variable length
                    attn.append([1] * len(ids))
                input_ids.append(ids)

            if mask_pad:                           # uniform length
                ids_t = torch.tensor(input_ids, dtype=torch.long)
                am_t = torch.tensor(attn, dtype=torch.long)
            else:                                  # pad batch only
                ids_t = torch.nn.utils.rnn.pad_sequence(
                    [torch.tensor(x) for x in input_ids], batch_first=True,
                    padding_value=0)
                am_t = torch.nn.utils.rnn.pad_sequence(
                    [torch.tensor(x) for x in attn], batch_first=True,
                    padding_value=0)

            h = self.bert(input_ids=ids_t, attention_mask=am_t)[0]  # [B,L,768]
            e = self.linear(h)                                        # [B,L,128]
            e = torch.nn.functional.normalize(e, dim=-1)

            am = am_t.bool()
            for b in range(len(batch)):
                emb = e[b][am[b]]                 # real tokens only
                chunks.append(emb.numpy().astype(np.float32))
                lengths.append(int(am[b].sum()))

            if (start // batch_size) % 50 == 0:
                done = start + len(batch)
                rate = done / max(time.time() - t0, 1e-9)
                eta = (n - done) / max(rate, 1e-9)
                print(f"    [{desc}] {done}/{n} ({rate:.1f} docs/s, "
                      f"ETA {eta/60:.0f}m)", flush=True)

        embeds = np.vstack(chunks)
        print(f"  [{desc}] done in {(time.time()-t0)/60:.1f}m | "
              f"{embeds.shape[0]} tokens")
        return embeds, np.array(lengths, dtype=np.int64)


def maxsim_topk(q_emb, q_len, d_emb, d_len, top_k, block_tokens=1_000_000):
    """Brute-force MaxSim retrieval over doc-aligned blocks.

    Docs are grouped greedily into blocks of ~block_tokens tokens so no doc
    ever spans two blocks (avoids missed/uninitialized scores).

    q_emb: [Σq_len, 128]; d_emb: [T, 128]; d_len: [N]
    Returns rankings [Q, top_k].
    """
    q_starts = np.concatenate([[0], np.cumsum(q_len)[:-1]])
    d_starts = np.concatenate([[0], np.cumsum(d_len)[:-1]])
    n_docs = len(d_len)
    n_queries = len(q_len)
    k = min(top_k, n_docs)

    # ---- doc-aligned blocks: list of (token_lo, token_hi, doc_lo, doc_hi)
    blocks, dlo = [], 0
    while dlo < n_docs:
        dhi = dlo
        while dhi < n_docs and (d_starts[dhi] - d_starts[dlo]) < block_tokens:
            dhi += 1
        blocks.append((int(d_starts[dlo]),
                       int(d_starts[dlo] + d_len[dlo:dhi].sum()), dlo, dhi))
        dlo = dhi

    rankings = np.empty((n_queries, k), dtype=np.int64)
    t0 = time.time()
    for qi in range(n_queries):
        q = q_emb[q_starts[qi]:q_starts[qi] + q_len[qi]]   # [32, 128]
        scores = np.empty(n_docs, dtype=np.float32)
        for tlo, thi, dlo, dhi in blocks:
            sim = q @ d_emb[tlo:thi].T                      # [32, block]
            starts = d_starts[dlo:dhi] - tlo
            mx = np.maximum.reduceat(sim, starts, axis=1)   # [32, n_docs_blk]
            scores[dlo:dhi] = mx.sum(axis=0)
        if qi % 500 == 0:
            rate = (qi + 1) / (time.time() - t0)
            print(f"    [maxsim] {qi}/{n_queries} ({rate:.1f} q/s, "
                  f"ETA {(n_queries-qi)/rate/60:.0f}m)", flush=True)
        part = np.argpartition(-scores, k - 1)[:k]
        rankings[qi] = part[np.argsort(-scores[part])]
    return rankings


def main():
    parser = argparse.ArgumentParser(
        description="ColBERTv2 baseline (shared test-subset protocol)",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    add_protocol_args(parser)
    parser.add_argument("--model-path", default=MODEL_PATH)
    parser.add_argument("--doc-maxlen", type=int, default=180)
    parser.add_argument("--query-maxlen", type=int, default=32)
    parser.add_argument("--doc-batch", type=int, default=96)
    parser.add_argument("--query-batch", type=int, default=256)
    parser.add_argument("--threads", type=int, default=104)
    parser.add_argument("--output", default=None,
                        help="Output JSON path (default: results/ColBERTv2.json)")
    args = parser.parse_args()

    print("=" * 78)
    print(f"ColBERTv2 baseline (doc_maxlen={args.doc_maxlen}, "
          f"query_maxlen={args.query_maxlen})")
    print("=" * 78)

    # ---- shared protocol (defines the test subset) ----
    protocol = prepare_protocol(args.emb_dir, args.n_clusters,
                                args.train_ratio, args.seed,
                        split_file=getattr(args, "split_file", None))
    test_idx = protocol["test_idx"]

    # ---- load texts ----
    import json
    texts_path = os.path.join(args.emb_dir, "skill_texts.json")
    print(f"\nLoading skill texts from {texts_path} ...")
    with open(texts_path, "r", encoding="utf-8") as f:
        skill_texts = json.load(f)
    print(f"  loaded {len(skill_texts)} texts")
    test_queries = [protocol["query_meta"][i]["question"] for i in test_idx]

    # ---- encode ----
    print(f"\n--- Encoding docs ({len(skill_texts)}, maxlen={args.doc_maxlen}) ---")
    if not os.path.isdir(args.model_path):
        raise FileNotFoundError(f"ColBERT model not found: {args.model_path} "
                                f"(override with --model-path)")
    enc = ColBERTOnCPU(args.model_path, threads=args.threads)
    d_emb, d_len = enc.encode(skill_texts, D_TOKEN_ID, args.doc_maxlen,
                              args.doc_batch, mask_pad=False, desc="docs")
    del skill_texts

    print(f"\n--- Encoding queries ({len(test_queries)}, "
          f"maxlen={args.query_maxlen}) ---")
    q_emb, q_len = enc.encode(test_queries, Q_TOKEN_ID, args.query_maxlen,
                              args.query_batch, mask_pad=True, desc="queries")
    del enc

    # ---- MaxSim retrieval ----
    print(f"\n--- MaxSim retrieval (top-{args.top_k}) ---")
    t0 = time.time()
    rankings = maxsim_topk(q_emb, q_len, d_emb, d_len, args.top_k)
    print(f"  done in {(time.time()-t0)/60:.1f}m")

    config = {
        "method": "ColBERTv2 (colbert-150000)",
        "model_path": args.model_path,
        "doc_maxlen": args.doc_maxlen,
        "query_maxlen": args.query_maxlen,
        "dim": 128,
        "emb_dir": args.emb_dir,
        "n_clusters": args.n_clusters,
        "train_ratio": args.train_ratio,
        "seed": args.seed,
        "top_k": args.top_k,
        "n_skills": int(len(d_len)),
        "n_queries_eval": int(len(test_idx)),
        "eval_queries": "shared_test_subset",
    }
    out = args.output or "results/ColBERTv2.json"
    print(f"\n--- Evaluation (shared test subset: {len(test_idx)} queries) ---")
    evaluate_on_test(rankings, protocol,
                     title=f"ColBERTv2 (doc_maxlen={args.doc_maxlen}) "
                           f"[test subset]",
                     config=config, out_path=out)

    print("\nDone.")


if __name__ == "__main__":
    main()
