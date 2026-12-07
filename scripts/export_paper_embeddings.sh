#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
model=models/Qwen3-Embedding-0.6B
python scripts/export_embeddings.py --model-path "$model" --corpus-path sra-bench/corpus/corpus.json \
    --instances-dir sra-bench/instances --output-dir embeddings_sra --skill-max-seq-length 8192 \
    --query-max-seq-length 1024 --encode-batch-size 2
python scripts/export_skillret_embeddings.py --model-path "$model" --data-root skillret --split test \
    --output-dir embeddings_skillret --skill-max-seq-length 8192 --query-max-seq-length 1024 --encode-batch-size 2
