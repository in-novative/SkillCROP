#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
mkdir -p results
for ds in sra skillret; do
    python -m "experiments.canonical_$ds"
    for experiment in ablation lodo; do
        python -m "experiments.canonical_$experiment" --emb-dir "embeddings_$ds" --split-file "splits/${ds}_canonical.json" \
            --canonical "results/canonical_$ds.json" --output "results/${experiment}_$ds.json"
    done
    python -m experiments.canonical_mechanism --dataset "$ds"
    python -m "experiments.canonical_${ds}_rerank" --model-path models/Qwen3-Reranker-0.6B
    bge_dir=embeddings_bge
    if [[ "$ds" == skillret ]]; then bge_dir=embeddings_skillret_bge_base; fi
    python baselines/bge_export_embeddings.py --benchmark "$ds" --model base \
        --model-path models/bge-base-en-v1.5 --output-dir "$bge_dir"
    python -m experiments.canonical_encoder_bge --dataset "$ds"
    python -m experiments.mechanism_v2_corruption --dataset "$ds"
    python -m experiments.mechanism_v2_spectrum --dataset "$ds" --n-perm 1000
done
python -m experiments.mechanism_v2_report --dataset all
