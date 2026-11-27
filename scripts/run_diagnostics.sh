#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
mkdir -p results
for ds in sra skillret; do
    python "canonical_$ds.py"
    for experiment in ablation lodo; do
        python "canonical_$experiment.py" --emb-dir "embeddings_$ds" --split-file "splits/${ds}_canonical.json" \
            --canonical "results/canonical_$ds.json" --output "results/${experiment}_$ds.json"
    done
    python canonical_mechanism.py --dataset "$ds"
    python "canonical_${ds}_rerank.py" --model-path models/Qwen3-Reranker-0.6B
    bge_dir=embeddings_bge
    if [[ "$ds" == skillret ]]; then bge_dir=embeddings_skillret_bge_base; fi
    python baselines/bge_export_embeddings.py --benchmark "$ds" --model base \
        --model-path models/bge-base-en-v1.5 --output-dir "$bge_dir"
    python canonical_encoder_bge.py --dataset "$ds"
    python scripts/mechanism_v2_corruption.py --dataset "$ds"
    python scripts/mechanism_v2_spectrum.py --dataset "$ds" --n-perm 1000
done
python scripts/mechanism_v2_report.py --dataset all
