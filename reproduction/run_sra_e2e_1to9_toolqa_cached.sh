#!/usr/bin/env bash
set -Eeuo pipefail

usage() {
  cat <<'EOF'
Usage:
  run_sra_e2e_1to9_toolqa_cached.sh --run-dir DIR [options]

Runs the six-domain SRA end-to-end evaluation, including ToolQA. The first
vLLM model is loaded on the selected GPUs before ToolQA's one-time CPU index build,
and stays resident through that model's evaluation phase. ToolQA corpus vectors
are cached in the run directory and reused by workers.

Required:
  --run-dir DIR                 New run directory, or existing directory with --resume

GPU options:
  --gpu-ids CSV                 Visible GPU ordinals, e.g. 0 or 0,1 (default: 0)
  --tp-size N                   vLLM tensor parallel size (default: 1)
  --workers-per-replica N       Agent workers per vLLM replica (default: 1)
  --gpu-memory-utilization X    vLLM memory fraction (default: 0.80)
  --cpu-threads N               CPU threads shared across workers (default: 16)
  --base-port N                 First local vLLM port (default: 8100)

Run control:
  --resume                      Resume an initialized run; scientific settings must match
  --resume-allow-runner-code-mismatch
                                Allow only runner_code_hash or retrieval code_hash mismatch; retain recorded identities
  --retry-failed                Retry terminal failed tasks; requires --resume
  --prepare-only                Validate and write the task plan, without starting vLLM
  --limit-per-domain N          Smoke limit; use a separate run directory from full run
  --smoke                       Defaults to qwen + llm_direct/skillcrop + 10/domain
  --python PATH                 Python executable (default: python)

Experiment options (comma-separated):
  --models CSV                  qwen,llama
  --methods CSV                 llm_direct,oracle,llm_selection,progressive_disclosure,skillcrop
  --domains CSV                 theoremqa,logicbench,toolqa,champ,medcalcbench,bigcodebench
  --repeat-seeds CSV            42
  --calibration-ratio FLOAT     0.1
  --split-seed N                42
  --max-tokens N                4096
  --context-length N            32768
  --max-steps N                 20
  --tool-timeout SEC            600
  --task-timeout SEC            3600
  --request-timeout SEC         600
  --max-retries N               2
  --temperature FLOAT           0.7

Path overrides:
  --data-root DIR               Default: project/sra-bench
  --official-root DIR           Default: external/SR-Agents
  --toolqa-data-dir DIR         Default: official ToolQA external_corpus
  --embedding-run-dir DIR       Default: results/table1/sra_bench
  --tool-embedding-model-path DIR  Default: models/all-mpnet-base-v2
  --qwen-model-path DIR         Default: models/Qwen3-4B
  --llama-model-path DIR        Default: models/Llama-3.1-8B-Instruct
  -h, --help                    Show this help

Examples:
  # Two GPUs, two independent replicas:
  ./run_sra_e2e_1to9_toolqa_cached.sh --run-dir repro_runs/e2e_1to9_all_01 --gpu-ids 0,1

  # Resume the same run after interruption:
  ./run_sra_e2e_1to9_toolqa_cached.sh --run-dir repro_runs/e2e_1to9_all_01 --gpu-ids 0,1 --resume

  # Prepare only, then resume later to execute:
  ./run_sra_e2e_1to9_toolqa_cached.sh --run-dir repro_runs/e2e_1to9_all_02 --gpu-ids 0,1 --prepare-only
EOF
}

die() {
  printf 'ERROR: %s\n' "$*" >&2
  exit 1
}

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd -P)"
PROJECT_DIR="$(cd -- "$SCRIPT_DIR/.." && pwd -P)"

RUN_DIR=""
PYTHON_BIN="python"
GPU_IDS_CSV="0"
TP_SIZE=1
WORKERS_PER_REPLICA=1
GPU_MEMORY_UTILIZATION="0.80"
CPU_THREADS=16
BASE_PORT=8100
MODELS_CSV="qwen,llama"
METHODS_CSV="llm_direct,oracle,llm_selection,progressive_disclosure,skillcrop"
DOMAINS_CSV="theoremqa,logicbench,toolqa,champ,medcalcbench,bigcodebench"
REPEAT_SEEDS="42"
CALIBRATION_RATIO="0.1"
SPLIT_SEED=42
TEMPERATURE="0.7"
MAX_TOKENS=4096
CONTEXT_LENGTH=32768
MAX_STEPS=20
TOOL_TIMEOUT=600
TASK_TIMEOUT=3600
REQUEST_TIMEOUT=600
MAX_RETRIES=2
LIMIT_PER_DOMAIN=0
RESUME=0
RESUME_ALLOW_RUNNER_CODE_MISMATCH=0
RETRY_FAILED=0
PREPARE_ONLY=0
SMOKE=0
MODELS_SET=0
METHODS_SET=0
LIMIT_SET=0

DATA_ROOT="$PROJECT_DIR/sra-bench"
OFFICIAL_ROOT="$PROJECT_DIR/external/SR-Agents"
TOOLQA_DATA_DIR="$OFFICIAL_ROOT/data/external/toolqa/external_corpus"
EMBEDDING_RUN_DIR="$PROJECT_DIR/results/table1/sra_bench"
TOOL_EMBEDDING_MODEL_PATH="$PROJECT_DIR/models/all-mpnet-base-v2"
QWEN_MODEL_PATH="$PROJECT_DIR/models/Qwen3-4B"
LLAMA_MODEL_PATH="$PROJECT_DIR/models/Llama-3.1-8B-Instruct"

while (($#)); do
  case "$1" in
    --run-dir) (($# >= 2)) || die "--run-dir requires a value"; RUN_DIR="$2"; shift 2 ;;
    --python) (($# >= 2)) || die "--python requires a value"; PYTHON_BIN="$2"; shift 2 ;;
    --gpu-ids) (($# >= 2)) || die "--gpu-ids requires a value"; GPU_IDS_CSV="$2"; shift 2 ;;
    --tp-size) (($# >= 2)) || die "--tp-size requires a value"; TP_SIZE="$2"; shift 2 ;;
    --workers-per-replica) (($# >= 2)) || die "--workers-per-replica requires a value"; WORKERS_PER_REPLICA="$2"; shift 2 ;;
    --gpu-memory-utilization) (($# >= 2)) || die "--gpu-memory-utilization requires a value"; GPU_MEMORY_UTILIZATION="$2"; shift 2 ;;
    --cpu-threads) (($# >= 2)) || die "--cpu-threads requires a value"; CPU_THREADS="$2"; shift 2 ;;
    --base-port) (($# >= 2)) || die "--base-port requires a value"; BASE_PORT="$2"; shift 2 ;;
    --models) (($# >= 2)) || die "--models requires a value"; MODELS_CSV="$2"; MODELS_SET=1; shift 2 ;;
    --methods) (($# >= 2)) || die "--methods requires a value"; METHODS_CSV="$2"; METHODS_SET=1; shift 2 ;;
    --domains) (($# >= 2)) || die "--domains requires a value"; DOMAINS_CSV="$2"; shift 2 ;;
    --repeat-seeds) (($# >= 2)) || die "--repeat-seeds requires a value"; REPEAT_SEEDS="$2"; shift 2 ;;
    --calibration-ratio) (($# >= 2)) || die "--calibration-ratio requires a value"; CALIBRATION_RATIO="$2"; shift 2 ;;
    --split-seed) (($# >= 2)) || die "--split-seed requires a value"; SPLIT_SEED="$2"; shift 2 ;;
    --temperature) (($# >= 2)) || die "--temperature requires a value"; TEMPERATURE="$2"; shift 2 ;;
    --max-tokens) (($# >= 2)) || die "--max-tokens requires a value"; MAX_TOKENS="$2"; shift 2 ;;
    --context-length) (($# >= 2)) || die "--context-length requires a value"; CONTEXT_LENGTH="$2"; shift 2 ;;
    --max-steps) (($# >= 2)) || die "--max-steps requires a value"; MAX_STEPS="$2"; shift 2 ;;
    --tool-timeout) (($# >= 2)) || die "--tool-timeout requires a value"; TOOL_TIMEOUT="$2"; shift 2 ;;
    --task-timeout) (($# >= 2)) || die "--task-timeout requires a value"; TASK_TIMEOUT="$2"; shift 2 ;;
    --request-timeout) (($# >= 2)) || die "--request-timeout requires a value"; REQUEST_TIMEOUT="$2"; shift 2 ;;
    --max-retries) (($# >= 2)) || die "--max-retries requires a value"; MAX_RETRIES="$2"; shift 2 ;;
    --limit-per-domain) (($# >= 2)) || die "--limit-per-domain requires a value"; LIMIT_PER_DOMAIN="$2"; LIMIT_SET=1; shift 2 ;;
    --data-root) (($# >= 2)) || die "--data-root requires a value"; DATA_ROOT="$2"; shift 2 ;;
    --official-root) (($# >= 2)) || die "--official-root requires a value"; OFFICIAL_ROOT="$2"; shift 2 ;;
    --toolqa-data-dir) (($# >= 2)) || die "--toolqa-data-dir requires a value"; TOOLQA_DATA_DIR="$2"; shift 2 ;;
    --embedding-run-dir) (($# >= 2)) || die "--embedding-run-dir requires a value"; EMBEDDING_RUN_DIR="$2"; shift 2 ;;
    --tool-embedding-model-path) (($# >= 2)) || die "--tool-embedding-model-path requires a value"; TOOL_EMBEDDING_MODEL_PATH="$2"; shift 2 ;;
    --qwen-model-path) (($# >= 2)) || die "--qwen-model-path requires a value"; QWEN_MODEL_PATH="$2"; shift 2 ;;
    --llama-model-path) (($# >= 2)) || die "--llama-model-path requires a value"; LLAMA_MODEL_PATH="$2"; shift 2 ;;
    --resume) RESUME=1; shift ;;
    --resume-allow-runner-code-mismatch) RESUME_ALLOW_RUNNER_CODE_MISMATCH=1; shift ;;
    --retry-failed) RETRY_FAILED=1; shift ;;
    --prepare-only) PREPARE_ONLY=1; shift ;;
    --smoke) SMOKE=1; shift ;;
    -h|--help) usage; exit 0 ;;
    *) die "Unknown option: $1 (see --help)" ;;
  esac
done

[[ -n "$RUN_DIR" ]] || { usage >&2; die "--run-dir is required"; }
[[ "$TP_SIZE" =~ ^[1-9][0-9]*$ ]] || die "--tp-size must be a positive integer"
[[ "$WORKERS_PER_REPLICA" =~ ^[1-9][0-9]*$ ]] || die "--workers-per-replica must be a positive integer"
[[ "$CPU_THREADS" =~ ^[1-9][0-9]*$ ]] || die "--cpu-threads must be a positive integer"
[[ "$BASE_PORT" =~ ^[1-9][0-9]*$ ]] || die "--base-port must be a positive integer"
[[ "$SPLIT_SEED" =~ ^[0-9]+$ ]] || die "--split-seed must be a nonnegative integer"
[[ "$LIMIT_PER_DOMAIN" =~ ^[0-9]+$ ]] || die "--limit-per-domain must be a nonnegative integer"
[[ "$MAX_RETRIES" =~ ^[0-9]+$ ]] || die "--max-retries must be a nonnegative integer"
[[ "$GPU_MEMORY_UTILIZATION" =~ ^0?\.[0-9]+$ ]] || die "--gpu-memory-utilization must be between 0 and 1"
awk -v x="$GPU_MEMORY_UTILIZATION" 'BEGIN { exit !(x > 0 && x < 1) }' || die "--gpu-memory-utilization must be between 0 and 1"
[[ "$RETRY_FAILED" -eq 0 || "$RESUME" -eq 1 ]] || die "--retry-failed requires --resume"
[[ "$RESUME_ALLOW_RUNNER_CODE_MISMATCH" -eq 0 || "$RESUME" -eq 1 ]] || die "--resume-allow-runner-code-mismatch requires --resume"
[[ "$PYTHON_BIN" == */* ]] || command -v "$PYTHON_BIN" >/dev/null 2>&1 || die "Python executable not found: $PYTHON_BIN"

if [[ "$SMOKE" -eq 1 ]]; then
  [[ "$MODELS_SET" -eq 1 ]] || MODELS_CSV="qwen"
  [[ "$METHODS_SET" -eq 1 ]] || METHODS_CSV="llm_direct,skillcrop"
  [[ "$LIMIT_SET" -eq 1 ]] || LIMIT_PER_DOMAIN=10
fi

IFS=',' read -r -a GPU_IDS <<< "$GPU_IDS_CSV"
IFS=',' read -r -a MODELS <<< "$MODELS_CSV"
IFS=',' read -r -a METHODS <<< "$METHODS_CSV"
IFS=',' read -r -a DOMAINS <<< "$DOMAINS_CSV"
IFS=',' read -r -a SEEDS <<< "$REPEAT_SEEDS"

validate_nonempty_array() {
  local label="$1"; shift
  (($# > 0)) || die "$label must not be empty"
  local item
  for item in "$@"; do
    [[ -n "$item" ]] || die "$label contains an empty entry"
  done
}
validate_nonempty_array "GPU IDs" "${GPU_IDS[@]}"
validate_nonempty_array "models" "${MODELS[@]}"
validate_nonempty_array "methods" "${METHODS[@]}"
validate_nonempty_array "domains" "${DOMAINS[@]}"
validate_nonempty_array "repeat seeds" "${SEEDS[@]}"

for id in "${GPU_IDS[@]}"; do [[ "$id" =~ ^[0-9]+$ ]] || die "GPU IDs must be comma-separated visible ordinals, got: $id"; done
for ((i=0; i<${#GPU_IDS[@]}; i++)); do
  for ((j=i+1; j<${#GPU_IDS[@]}; j++)); do
    [[ "${GPU_IDS[i]}" != "${GPU_IDS[j]}" ]] || die "Duplicate GPU ID: ${GPU_IDS[i]}"
  done
done
NUM_GPUS=${#GPU_IDS[@]}
(( NUM_GPUS % TP_SIZE == 0 )) || die "GPU count ($NUM_GPUS) must be divisible by tp-size ($TP_SIZE)"
REPLICAS=$((NUM_GPUS / TP_SIZE))
(( BASE_PORT + REPLICAS - 1 <= 65535 )) || die "Base port plus replica count exceeds TCP port range"

if [[ "$RESUME" -eq 1 ]]; then
  [[ -f "$RUN_DIR/config.json" ]] || die "--resume requires $RUN_DIR/config.json"
else
  if [[ -d "$RUN_DIR" ]] && [[ -n "$(find "$RUN_DIR" -mindepth 1 -maxdepth 1 -print -quit)" ]]; then
    die "Run directory is nonempty: $RUN_DIR. Use --resume with the same scientific settings, or choose a new directory."
  fi
fi

[[ -d "$DATA_ROOT" ]] || die "Missing SRA data root: $DATA_ROOT"
[[ -d "$OFFICIAL_ROOT/src/sragents" ]] || die "Missing official SR-Agents code: $OFFICIAL_ROOT/src/sragents"
[[ -f "$DATA_ROOT/corpus/corpus.json" ]] || die "Missing corpus.json under $DATA_ROOT"
[[ -f "$EMBEDDING_RUN_DIR/embeddings.npz" ]] || die "Missing cached embeddings: $EMBEDDING_RUN_DIR/embeddings.npz"
[[ -f "$EMBEDDING_RUN_DIR/encoding.json" ]] || die "Missing embedding contract: $EMBEDDING_RUN_DIR/encoding.json"
[[ -f "$TOOL_EMBEDDING_MODEL_PATH/config.json" ]] || die "Missing local ToolQA encoder: $TOOL_EMBEDDING_MODEL_PATH"
[[ -f "$TOOL_EMBEDDING_MODEL_PATH/modules.json" ]] || die "Not a sentence-transformers model directory: $TOOL_EMBEDDING_MODEL_PATH"

for model in "${MODELS[@]}"; do
  case "$model" in
    qwen) [[ -f "$QWEN_MODEL_PATH/config.json" ]] || die "Missing Qwen model config: $QWEN_MODEL_PATH/config.json" ;;
    llama) [[ -f "$LLAMA_MODEL_PATH/config.json" ]] || die "Missing Llama model config: $LLAMA_MODEL_PATH/config.json" ;;
    *) die "Unsupported model '$model'; use qwen and/or llama" ;;
  esac
done

TOOLQA_FILES=(
  flights/Combined_Flights_2022.csv
  coffee/coffee_price.csv
  airbnb/Airbnb_Open_Data.csv
  yelp/yelp_academic_dataset_business.json
  dblp/paper_net.pkl
  dblp/author_net.pkl
  dblp/title2id_dict.pkl
  dblp/author2id_dict.pkl
  dblp/id2title_dict.pkl
  dblp/id2author_dict.pkl
  agenda/agenda_descriptions_merged.jsonl
  scirex/Preprocessed_Scirex.jsonl
)
for relpath in "${TOOLQA_FILES[@]}"; do
  [[ -f "$TOOLQA_DATA_DIR/$relpath" ]] || die "Missing ToolQA data file: $TOOLQA_DATA_DIR/$relpath"
done

export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export HF_DATASETS_OFFLINE=1
export HF_HUB_DISABLE_TELEMETRY=1
export VLLM_NO_USAGE_STATS=1
export TOKENIZERS_PARALLELISM=false

"$PYTHON_BIN" - <<'PY'
import importlib
import sys
required = ['numpy', 'scipy', 'sklearn', 'threadpoolctl', 'torch', 'transformers',
            'sentence_transformers', 'openai']
missing = []
for name in required:
    try:
        importlib.import_module(name)
    except Exception as exc:
        missing.append(f'{name}: {type(exc).__name__}: {exc}')
if missing:
    print('Missing or broken Python dependencies:', file=sys.stderr)
    print('\n'.join(missing), file=sys.stderr)
    raise SystemExit(1)
print('Python dependencies available.')
PY

if [[ "$PREPARE_ONLY" -eq 0 ]]; then
  command -v nvidia-smi >/dev/null 2>&1 || die "nvidia-smi not found; activate the allocated GPU environment"
  nvidia-smi -L || die "nvidia-smi cannot communicate with the NVIDIA driver"
  "$PYTHON_BIN" - "${GPU_IDS[@]}" <<'PY'
import sys
import torch
ids = [int(x) for x in sys.argv[1:]]
if not torch.cuda.is_available():
    raise SystemExit('PyTorch reports CUDA unavailable')
count = torch.cuda.device_count()
for i in ids:
    if i >= count:
        raise SystemExit(f'Requested visible GPU {i}, but PyTorch sees only {count} GPU(s)')
    with torch.cuda.device(i):
        p = torch.cuda.get_device_properties(i)
        if not torch.cuda.is_bf16_supported():
            raise SystemExit(f'{p.name} (visible GPU {i}) does not support BF16; runner uses BF16')
        print(f'GPU {i}: {p.name}, {p.total_memory / 1024**3:.1f} GiB, BF16 supported')
try:
    import vllm
    print(f'vLLM: {vllm.__version__}')
except Exception as exc:
    raise SystemExit(f'vLLM import failed: {type(exc).__name__}: {exc}')
PY
  "$PYTHON_BIN" - "$BASE_PORT" "$REPLICAS" <<'PY'
import socket
import sys
base, replicas = int(sys.argv[1]), int(sys.argv[2])
for port in range(base, base + replicas):
    with socket.socket() as sock:
        try:
            sock.bind(('127.0.0.1', port))
        except OSError as exc:
            raise SystemExit(f'Port {port} is unavailable: {exc}')
print(f'Ports {base}-{base + replicas - 1} are free.')
PY
fi

mkdir -p "$(dirname -- "$RUN_DIR")"
printf 'Run directory: %s\n' "$RUN_DIR"
printf 'Models: %s | Methods: %s | Domains: %s\n' "$MODELS_CSV" "$METHODS_CSV" "$DOMAINS_CSV"
printf 'Calibration/test: %s / seed %s | GPUs: %s | tp-size: %s | replicas: %s\n' \
  "$CALIBRATION_RATIO" "$SPLIT_SEED" "$GPU_IDS_CSV" "$TP_SIZE" "$REPLICAS"
printf 'ToolQA encoder: %s (CPU runtime embedding enabled)\n' "$TOOL_EMBEDDING_MODEL_PATH"

COMMON_ARGS=(
  --data-root "$DATA_ROOT"
  --official-root "$OFFICIAL_ROOT"
  --toolqa-data-dir "$TOOLQA_DATA_DIR"
  --embedding-run-dir "$EMBEDDING_RUN_DIR"
  --qwen-model-path "$QWEN_MODEL_PATH"
  --llama-model-path "$LLAMA_MODEL_PATH"
  --tool-embedding-model-path "$TOOL_EMBEDDING_MODEL_PATH"
  --allow-toolqa-runtime-embedding
  --calibration-ratio "$CALIBRATION_RATIO"
  --split-seed "$SPLIT_SEED"
  --models "${MODELS[@]}"
  --methods "${METHODS[@]}"
  --domains "${DOMAINS[@]}"
  --repeat-seeds "$REPEAT_SEEDS"
  --num-gpus "$NUM_GPUS"
  --gpu-ids "$GPU_IDS_CSV"
  --tp-size "$TP_SIZE"
  --workers-per-replica "$WORKERS_PER_REPLICA"
  --cpu-threads "$CPU_THREADS"
  --gpu-memory-utilization "$GPU_MEMORY_UTILIZATION"
  --base-port "$BASE_PORT"
  --temperature "$TEMPERATURE"
  --max-tokens "$MAX_TOKENS"
  --context-length "$CONTEXT_LENGTH"
  --max-steps "$MAX_STEPS"
  --tool-timeout "$TOOL_TIMEOUT"
  --task-timeout "$TASK_TIMEOUT"
  --request-timeout "$REQUEST_TIMEOUT"
  --max-retries "$MAX_RETRIES"
  --limit-per-domain "$LIMIT_PER_DOMAIN"
)
if [[ "$RESUME_ALLOW_RUNNER_CODE_MISMATCH" -eq 1 ]]; then
  COMMON_ARGS+=(--resume-allow-runner-code-mismatch)
fi

PREPARE_ARGS=(--run-dir "$RUN_DIR" "${COMMON_ARGS[@]}" --stage prepare)
if [[ "$RESUME" -eq 1 ]]; then
  PREPARE_ARGS+=(--resume)
fi
PREPARE_LOG="${RUN_DIR}.prepare.log"
printf 'Preparing and validating the run plan...\n'
if ! "$PYTHON_BIN" -u "$SCRIPT_DIR/run_sra_e2e_toolqa_cached.py" "${PREPARE_ARGS[@]}" 2>&1 | tee -a "$PREPARE_LOG"; then
  die "Preparation failed; see $PREPARE_LOG"
fi

if [[ "$PREPARE_ONLY" -eq 1 ]]; then
  printf 'Preparation complete. To execute later, rerun with --resume and the same scientific options.\n'
  exit 0
fi

RUN_ARGS=(--run-dir "$RUN_DIR" "${COMMON_ARGS[@]}" --stage all --resume)
if [[ "$RETRY_FAILED" -eq 1 ]]; then
  RUN_ARGS+=(--retry-failed)
fi
printf 'Starting end-to-end evaluation. Log: %s/console.log\n' "$RUN_DIR"
if ! "$PYTHON_BIN" -u "$SCRIPT_DIR/run_sra_e2e_toolqa_cached.py" "${RUN_ARGS[@]}" 2>&1 | tee -a "$RUN_DIR/console.log"; then
  die "Evaluation stopped with an error. Inspect $RUN_DIR/status.json, console.log, and server_logs/. Resume with --resume; add --retry-failed only for terminal failures."
fi

printf 'Evaluation command completed. Check %s/status.json and summary files.\n' "$RUN_DIR"
