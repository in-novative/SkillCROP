#!/usr/bin/env bash
# 本地模型 vLLM 部署脚本（OpenAI 兼容接口）
#   Qwen3-4B     -> http://localhost:8001/v1  (默认 GPU 0)
#   Llama-3.1-8B-Instruct -> http://localhost:8002/v1  (默认 GPU 1)
# 用法:
#   bash scripts/serve_local_models.sh start          # 启动两个模型
#   bash scripts/serve_local_models.sh start qwen     # 只启动 Qwen3-4B
#   bash scripts/serve_local_models.sh start llama    # 只启动 Llama-3.1-8B
#   bash scripts/serve_local_models.sh status         # 查看健康状态
#   bash scripts/serve_local_models.sh stop           # 停止全部
#   bash scripts/serve_local_models.sh stop llama      # 只停止 Llama
# 可用环境变量覆盖: QWEN_GPU / LLAMA_GPU / QWEN_PORT / LLAMA_PORT / UTIL
#                  QWEN_MAX_MODEL_LEN (默认40960) / LLAMA_MAX_MODEL_LEN (默认131072)
set -u
BASE="$(cd "$(dirname "$0")/.." && pwd)"
# GPU 选择优先级：显式 QWEN_GPU/LLAMA_GPU > 外部 CUDA_VISIBLE_DEVICES（第1/第2块）> 默认 0/1
_USER_CVD="${CUDA_VISIBLE_DEVICES:-}"
if [ -n "$_USER_CVD" ]; then
  IFS=',' read -r -a _DEVS <<< "$_USER_CVD"
  _DEFAULT_Q="${_DEVS[0]}"
  _DEFAULT_L="${_DEVS[1]:-${_DEVS[0]}}"
else
  _DEFAULT_Q=0
  _DEFAULT_L=1
fi
QWEN_GPU=${QWEN_GPU:-$_DEFAULT_Q}
LLAMA_GPU=${LLAMA_GPU:-$_DEFAULT_L}
QWEN_PORT=${QWEN_PORT:-8001}
LLAMA_PORT=${LLAMA_PORT:-8002}
# 模型路径与名称（如需换回 base 版: LLAMA_PATH=models/Llama-3.1-8B
#   LLAMA_NAME=Llama-3.1-8B LLAMA_CHAT_TEMPLATE=$BASE/scripts/llama31_chat_template.jinja）
LLAMA_PATH=${LLAMA_PATH:-models/Llama-3.1-8B-Instruct}
LLAMA_NAME=${LLAMA_NAME:-Llama-3.1-8B-Instruct}
LLAMA_CHAT_TEMPLATE=${LLAMA_CHAT_TEMPLATE:-}
# 上下文窗口：Qwen3-4B 原生上限 40960；Llama-3.1-8B 上限 131072（对齐论文 128K）
QWEN_MAX_MODEL_LEN=${QWEN_MAX_MODEL_LEN:-40960}
LLAMA_MAX_MODEL_LEN=${LLAMA_MAX_MODEL_LEN:-131072}
UTIL=${UTIL:-0.85}
LOG_DIR="$BASE/results/logs"
mkdir -p "$LOG_DIR"

wait_ready() {  # $1=port $2=name $3=logfile
  echo "等待 $2 (http://localhost:$1/v1/models) 就绪 ..."
  for i in $(seq 1 120); do
    if curl -s "http://localhost:$1/v1/models" | grep -q '"data"'; then
      echo "[OK] $2 已就绪（第 ${i} 次探测）"
      return 0
    fi
    if [ $((i % 6)) -eq 0 ]; then
      echo "  ... $2 仍在加载中（已等 $((i * 5 / 60)) 分钟），最新日志: $(tail -1 "$3" | cut -c1-120)"
    fi
    # 进程已退出则提前失败
    if ! pgrep -f "vllm serve .*$2" >/dev/null 2>&1 && \
       ! pgrep -f "port $1" >/dev/null 2>&1; then
      echo "[FAIL] $2 进程不存在（常见原因：显存不足/OOM）。" >&2
      echo "       查看日志: tail -50 $3" >&2
      echo "       解决: 换空闲卡（CUDA_VISIBLE_DEVICES=x,y）或降低占用: UTIL=0.75 bash $0 start" >&2
      return 1
    fi
    sleep 5
  done
  echo "[FAIL] $2 等待超时（10 分钟），请查看日志: tail -50 $3" >&2
  echo "       若为显存不足: 换卡（CUDA_VISIBLE_DEVICES）或 UTIL=0.75 重试" >&2
  return 1
}

start_qwen() {
  if curl -s "http://localhost:$QWEN_PORT/v1/models" | grep -q '"data"'; then
    echo "[SKIP] Qwen3-4B 已在运行"; return 0
  fi
  echo "启动 Qwen3-4B (GPU $QWEN_GPU, port $QWEN_PORT) ..."
  CUDA_VISIBLE_DEVICES=$QWEN_GPU nohup vllm serve models/Qwen3-4B \
    --served-model-name Qwen3-4B \
    --port "$QWEN_PORT" \
    --gpu-memory-utilization "$UTIL" \
    --max-model-len "$QWEN_MAX_MODEL_LEN" \
    > "$LOG_DIR/vllm_qwen3_4b.log" 2>&1 &
  echo "  日志: $LOG_DIR/vllm_qwen3_4b.log"
  wait_ready "$QWEN_PORT" "Qwen3-4B" "$LOG_DIR/vllm_qwen3_4b.log"
}

start_llama() {
  if curl -s "http://localhost:$LLAMA_PORT/v1/models" | grep -q '"data"'; then
    echo "[SKIP] Llama-3.1-8B 已在运行"; return 0
  fi
  echo "启动 $LLAMA_NAME ($LLAMA_PATH, GPU $LLAMA_GPU, port $LLAMA_PORT) ..."
  local tpl=()
  [ -n "$LLAMA_CHAT_TEMPLATE" ] && tpl=(--chat-template "$LLAMA_CHAT_TEMPLATE")
  CUDA_VISIBLE_DEVICES=$LLAMA_GPU nohup vllm serve "$LLAMA_PATH" \
    --served-model-name "$LLAMA_NAME" \
    --port "$LLAMA_PORT" \
    --gpu-memory-utilization "$UTIL" \
    --max-model-len "$LLAMA_MAX_MODEL_LEN" \
    "${tpl[@]}" \
    > "$LOG_DIR/vllm_llama31_8b.log" 2>&1 &
  echo "  日志: $LOG_DIR/vllm_llama31_8b.log"
  wait_ready "$LLAMA_PORT" "$LLAMA_NAME" "$LOG_DIR/vllm_llama31_8b.log"
}

do_status() {
  for spec in "$QWEN_PORT:Qwen3-4B" "$LLAMA_PORT:$LLAMA_NAME"; do
    port="${spec%%:*}"; name="${spec##*:}"
    if curl -s "http://localhost:$port/v1/models" | grep -q '"data"'; then
      echo "[UP]   $name (port $port)"
    else
      echo "[DOWN] $name (port $port)"
    fi
  done
}

do_stop() {  # $1 = all|qwen|llama
  local target="${1:-all}"
  echo "停止 vLLM 服务 ($target) ..."
  if [ "$target" = "all" ] || [ "$target" = "qwen" ]; then
    pkill -f "vllm serve models/Qwen3-4B" 2>/dev/null && echo "  Qwen3-4B 已停止"
  fi
  if [ "$target" = "all" ] || [ "$target" = "llama" ]; then
    pkill -f "vllm serve models/Llama-3.1-8B" 2>/dev/null && echo "  Llama 已停止"
  fi
  sleep 3; do_status
}

# 环境预检：vllm 无法 import 时提前报错（base 环境的 vllm 与 torch 不兼容）
if ! python -c "import vllm" >/dev/null 2>&1; then
  echo "[FAIL] 当前 conda 环境的 vllm 无法导入（base 环境存在不兼容版本）。" >&2
  echo "       请先: conda activate skillrl" >&2
  exit 1
fi

case "${1:-start}" in
  start)
    target="${2:-all}"
    [ "$target" = "all" ] || [ "$target" = "qwen" ] && start_qwen
    [ "$target" = "all" ] || [ "$target" = "llama" ] && start_llama
    ;;
  status) do_status ;;
  stop) do_stop "${2:-all}" ;;
  *) echo "用法: $0 {start [qwen|llama|all]|status|stop}"; exit 1 ;;
esac
