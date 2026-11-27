#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""把校准检索结果转成官方 SR-Agents retrieval JSON 格式。

用已冻结的校准 artifact（仅 train 拟合）对全部 5400 查询检索，
每数据集输出一个 {ds}-calib.json，供官方流水线
`sragents infer --provider topk --provider-arg source=... --provider-arg k=3` 使用。
"""
import importlib.util
import json
import os
import sys
from datetime import datetime, timezone

import numpy as np

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, REPO)

TOPK = 10  # 导出深度（在线注入取 k<=5）


def main():
    spec = importlib.util.spec_from_file_location(
        "calibration_pipeline", os.path.join(REPO, "calibration_pipeline.py"))
    cp = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(cp)

    emb_dir = os.path.join(REPO, "embeddings_sra")
    artifact_path = os.path.join(REPO, "results/e2e/calib_artifact.npz")
    out_dir = os.path.join(REPO, "results/official/retrieval")
    os.makedirs(out_dir, exist_ok=True)

    skill_emb, query_emb, skill_ids, query_meta = cp.load_embeddings(emb_dir)
    artifact = cp.load_calibration_artifact(artifact_path)
    skill_cal = cp.apply_calibration_to_new_skills(skill_emb, artifact)
    query_cal = cp.apply_calibration_to_new_query(query_emb, artifact)
    print(f"校准投影完成：skills {skill_cal.shape}, queries {query_cal.shape}, "
          f"rank={artifact.get('retained_rank')}")

    rankings = cp.retrieve_topk(query_cal, skill_cal, top_k=TOPK)

    # 按数据集分组
    by_ds = {}
    for i, meta in enumerate(query_meta):
        ds = meta.get("dataset", "unknown")
        topk = [{"skill_id": str(skill_ids[j]),
                 "score": round(1.0 / (r + 1), 6)}  # 排序用递减分
                for r, j in enumerate(rankings[i])]
        rec = {"instance_id": meta["query_id"],
               "gold_skill_ids": [str(g) for g in (meta.get("skill_annotations") or [])],
               "retrieved": topk}
        by_ds.setdefault(ds, []).append(rec)

    print(f"\n{'dataset':<16}{'n':>6}{'hit@1':>8}{'hit@3':>8}{'hit@5':>8}")
    tot_hit1 = tot_hit3 = tot_n = 0
    for ds in sorted(by_ds):
        recs = by_ds[ds]
        h = {k: 0 for k in (1, 3, 5)}
        n = 0
        for r in recs:
            gold = set(r["gold_skill_ids"])
            if gold:
                n += 1
                for k in h:
                    if gold & {x["skill_id"] for x in r["retrieved"][:k]}:
                        h[k] += 1
        out = {
            "metadata": {
                "dataset": ds, "retriever": "calibration(ours)",
                "top_k": TOPK, "corpus_size": len(skill_ids),
                "n_queries": len(recs),
                "timestamp": datetime.now(timezone.utc).isoformat(),
            },
            "metrics": {f"hit@{k}": round(h[k] / max(1, n), 4) for k in h},
            "results": recs,
        }
        path = os.path.join(out_dir, f"{ds}-calib.json")
        with open(path, "w", encoding="utf-8") as f:
            json.dump(out, f, ensure_ascii=False)
        tot_hit1 += h[1]; tot_hit3 += h[3]; tot_n += n
        print(f"{ds:<16}{len(recs):>6}{h[1]/max(1,n)*100:>8.2f}"
              f"{h[3]/max(1,n)*100:>8.2f}{h[5]/max(1,n)*100:>8.2f}")
    print(f"{'TOTAL':<16}{tot_n:>6}{tot_hit1/tot_n*100:>8.2f}"
          f"{tot_hit3/tot_n*100:>8.2f}")
    print(f"\n输出目录: {out_dir}")


if __name__ == "__main__":
    main()
