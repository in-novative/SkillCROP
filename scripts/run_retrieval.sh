#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
for dataset in sra_bench skillret; do
    python "reproduction/run_${dataset}.py" --data-root "${dataset/_/-}" \
        --run-dir "results/table1/$dataset" --model-path models/Qwen3-Embedding-0.6B \
        --calibration-ratio 0.05 --split-seed 42 --fit-seeds 42,0,1,2,7 \
        --methods tfidf bm25 raw_dense centering abtt zca csls_adapted cbie dense_prf rrf skillcrop "$@"
done
