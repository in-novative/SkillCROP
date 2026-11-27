#!/usr/bin/env bash
# 官方 SR-Agents 流水线编排：论文四基线（sragents experiment）+ calibration(ours, top-3)
#
# 用法:
#   bash scripts/run_official_pipeline.sh qwen                # Qwen3-4B 全部
#   bash scripts/run_official_pipeline.sh llama               # Llama-3.1-8B-Instruct 全部
#   bash scripts/run_official_pipeline.sh all                 # 两个模型
#   bash scripts/run_official_pipeline.sh summary             # 仅打印已有结果汇总
# 可用环境变量:
#   DATASETS="theoremqa champ"      # 限定数据集（默认全部 6 个）
#   THINKING=1                      # Qwen3 开启思考模式（默认关闭=对齐论文设置）
#   METHODS="llm_direct oracle_skill bm25_top1 bm25_select progressive_disclosure"
#                                    # 限定官方基线方法（默认全部；calib_top3 总是跑）
#   WORKERS=32                       # 并发
# 说明:
#   - 官方 experiment 断点续跑（已存在的 inference/eval 自动跳过）
#   - 默认对齐论文设置：temp 0.7 / max_tokens 4096 / 不开 thinking
#   - THINKING=1 时 Qwen3 加 --thinking --max-tokens 16384（label 自动带 _thinking 后缀）
set -euo pipefail
ROOT="$(cd -- "$(dirname -- "$0")/.." && pwd)"
cd "$ROOT"
OFFICIAL="$ROOT/external/SR-Agents"
WS=${WS:-$ROOT/results/official_runs}
INST="$ROOT/sra-bench/instances"
CALIB_RET=results/official/retrieval
DATASETS=${DATASETS:-"theoremqa logicbench toolqa medcalcbench champ bigcodebench"}
METHODS=${METHODS:-"llm_direct oracle_skill bm25_select progressive_disclosure"}
WORKERS=${WORKERS:-32}

MODEL_QWEN="Qwen3-4B"
MODEL_LLAMA="Llama-3.1-8B-Instruct"

ensure_bm25() {  # 阶段 0：官方 runner 只检查不生成 BM25 检索，缺失则在此补齐
  mkdir -p "$WS/retrieval"
  for ds in $DATASETS; do
    local out=$WS/retrieval/$ds-bm25.json
    if [ -f "$out" ]; then
      echo "--- bm25 检索已存在: $ds ---"
    else
      echo "--- 生成 bm25 top-50 检索: $ds ---"
      sragents retrieve --retriever bm25 \
        --corpus "$ROOT/sra-bench/corpus/corpus.json" \
        --instances "$INST/$ds.json" \
        --top-k 50 --output "$out"
    fi
  done
}

run_model() {
  local model=$1 api=$2 extra=$3
  local calib_label=calib_top3
  [[ $extra == *--thinking* ]] && calib_label=calib_top3_thinking
  echo "=============================================================="
  echo "模型: $model  ($api)  extra: $extra"
  echo "=============================================================="
  ensure_bm25
  # 阶段 1：官方论文四基线（自动 BM25 检索 + infer + evaluate）
  local ds_args=() m_args=()
  [ -n "${DATASETS}" ] && ds_args=(--dataset $DATASETS)
  [ -n "${METHODS}" ] && m_args=(--methods $METHODS)
  sragents experiment --exp main --model "$model" --api-base "$api" \
    --workspace "$WS" --workers "$WORKERS" $extra "${ds_args[@]}" "${m_args[@]}"

  # 阶段 2：calibration top-3（本方法）
  for ds in $DATASETS; do
    local engine=direct
    [ "$ds" = "toolqa" ] && engine=react
    local infer_out=$WS/inference/$ds/$model/$calib_label.jsonl
    local eval_out=$WS/eval/$ds/$model/$calib_label.json
    if [ ! -f "$infer_out" ]; then
      echo "--- $calib_label: infer $ds (engine=$engine) ---"
      sragents infer --instances "$INST/$ds.json" --output "$infer_out" \
        --model "$model" --api-base "$api" $extra \
        --provider topk \
        --provider-arg "source=$CALIB_RET/$ds-calib.json" \
        --provider-arg k=3 \
        --engine "$engine" --label "$calib_label"
    else
      echo "--- $calib_label: infer $ds 已存在，跳过 ---"
    fi
    if [ -f "$infer_out" ] && [ ! -f "$eval_out" ]; then
      sragents evaluate --input "$infer_out" --instances "$INST/$ds.json" \
        --output "$eval_out"
    fi
  done
}

summarize() {
  echo "================= 结果汇总 ================="
  echo "（路径: dataset/model/method.json）"
  find "$WS/eval" -name "*.json" 2>/dev/null | sort | while read -r f; do
    python3 - "$f" << 'PY'
import json, sys
f = sys.argv[1]
d = json.load(open(f))
m = d.get("metrics", {})
rel = f.split("/eval/", 1)[1] if "/eval/" in f else f
print(f"{rel:<58s} acc={m.get('accuracy', 0):.4f}  ({m.get('correct', 0)}/{m.get('total', 0)})")
PY
  done
}

case "${1:-all}" in
  qwen)
    QWEN_EXTRA=""
    [ "${THINKING:-0}" = "1" ] && QWEN_EXTRA="--thinking --max-tokens 16384"
    run_model "$MODEL_QWEN" "http://localhost:8001/v1" "$QWEN_EXTRA"
    summarize ;;
  llama)
    run_model "$MODEL_LLAMA" "http://localhost:8002/v1" ""
    summarize ;;
  all)
    QWEN_EXTRA=""
    [ "${THINKING:-0}" = "1" ] && QWEN_EXTRA="--thinking --max-tokens 16384"
    run_model "$MODEL_QWEN" "http://localhost:8001/v1" "$QWEN_EXTRA"
    run_model "$MODEL_LLAMA" "http://localhost:8002/v1" ""
    summarize ;;
  summary) summarize ;;
  *) echo "用法: $0 {qwen|llama|all|summary}"; exit 1 ;;
esac
