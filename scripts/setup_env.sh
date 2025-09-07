#!/usr/bin/env bash
set -euo pipefail

PYBIN="python3.11"
if ! command -v ${PYBIN} >/dev/null 2>&1; then
  PYBIN="python3.12"
fi
echo "Using Python: $(${PYBIN} --version)"

${PYBIN} -m venv ~/kvuniv
source ~/kvuniv/bin/activate
pip install --upgrade pip
pip install -r env/requirements.txt
# Optional accelerators: try flash-attn and vLLM with no build isolation so torch is visible
{ pip install --no-build-isolation flash-attn==2.8.3 && echo 'flash-attn installed'; } || echo 'flash-attn optional install failed'
{ pip install --no-build-isolation 'vllm==0.6.1' && echo 'vLLM installed'; } || \
{ pip install --no-build-isolation 'vllm-nightly' && echo 'vLLM nightly installed'; } || echo 'vLLM optional install failed'
python - <<'PY'
try:
    import torch
    print("CUDA:", torch.version.cuda, "PyTorch:", torch.__version__)
    print("CUDA available:", torch.cuda.is_available())
    if torch.cuda.is_available():
        print("Device:", torch.cuda.get_device_name(0))
        print("BF16 supported:", torch.cuda.is_bf16_supported())
except Exception as e:
    print("Torch probe failed:", e)
PY
