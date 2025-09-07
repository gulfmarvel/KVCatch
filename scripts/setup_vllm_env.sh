#!/usr/bin/env bash
set -euo pipefail

# This sets up an isolated micromamba env (py311) with vLLM.
# It does not touch the primary Python 3.12 environment.

ROOT_DIR="$(cd "$(dirname "$0")/.." && pwd)"
MAMBA_DIR="$ROOT_DIR/.mamba"
MAMBA_EXE="$MAMBA_DIR/bin/micromamba"
ENV_NAME="vllm311"

mkdir -p "$MAMBA_DIR"

if [[ ! -x "$MAMBA_EXE" ]]; then
  echo "Installing micromamba into $MAMBA_DIR..."
  curl -Ls https://micro.mamba.pm/api/micromamba/linux-64/latest | tar -xvj -C "$MAMBA_DIR" bin/micromamba > /dev/null
fi

eval "$("$MAMBA_EXE" shell hook -s bash)"

if ! micromamba env list | grep -q "^$ENV_NAME\b"; then
  echo "Creating env $ENV_NAME (py311)..."
  micromamba create -y -n "$ENV_NAME" python=3.11 pip
fi

micromamba activate "$ENV_NAME"
python -V

# Install vLLM and client deps. Pin a known working combo.
pip install --upgrade pip
# Pin numpy to 1.26.x to satisfy outlines/vllm stacks on py311
pip install --force-reinstall "numpy==1.26.4"
# Torch 2.3.1 pairs well with vLLM 0.4.2 wheels; install it explicitly
pip install "torch==2.3.1" --extra-index-url https://download.pytorch.org/whl/cu121 || true
# Core stack
pip install "vllm==0.4.2" "transformers==4.43.3" openai uvicorn fastapi tiktoken
# FlashAttention-2 for FA2 backend; try generic wheel first
pip install --no-build-isolation "flash-attn>=2.6.1,<2.7.0" || true

python - <<'PY'
import pkgutil
print('numpy present:', bool(pkgutil.find_loader('numpy')))
print('flash_attn present (vllm env):', bool(pkgutil.find_loader('flash_attn')))
PY

echo "vLLM env ready: run 'micromamba activate $ENV_NAME' to use it."
