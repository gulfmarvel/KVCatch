#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "$0")/.." && pwd)"
MAMBA_EXE="$ROOT_DIR/.mamba/bin/micromamba"
ENV_NAME="vllm311"

MODEL="${1:-Qwen/Qwen2.5-7B}"
PORT="${PORT:-8000}"
DTYPE="${DTYPE:-bfloat16}"
MAXLEN="${MAXLEN:-131072}"
TP="${TP:-1}"
NAME="${NAME:-served-model}"

eval "$($MAMBA_EXE shell hook -s bash)"
micromamba activate "$ENV_NAME"

export HF_HOME="$ROOT_DIR/.cache/huggingface"
export HUGGINGFACE_HUB_CACHE="$HF_HOME/hub"
export TRANSFORMERS_CACHE="$HF_HOME/transformers"
mkdir -p "$HUGGINGFACE_HUB_CACHE" "$TRANSFORMERS_CACHE" logs

CMD=(python -m vllm.entrypoints.openai.api_server \
  --model "$MODEL" \
  --served-model-name "$NAME" \
  --dtype "$DTYPE" \
  --tensor-parallel-size "$TP" \
  --max-model-len "$MAXLEN" \
  --port "$PORT")

echo "Launching vLLM server on :$PORT for $MODEL (TP=$TP, maxlen=$MAXLEN)"
nohup "${CMD[@]}" > "logs/vllm_server_${PORT}.log" 2>&1 &
echo $! > "logs/vllm_server_${PORT}.pid"
echo "PID: $(cat logs/vllm_server_${PORT}.pid)"

