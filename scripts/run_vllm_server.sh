#!/usr/bin/env bash
set -euo pipefail
source ~/kvuniv/bin/activate
MODEL="${1:-Qwen/Qwen2.5-7B}"
TP="${TP:-$(python - <<'PY'
try:
    import torch
    print(torch.cuda.device_count() if torch.cuda.is_available() else 1)
except Exception:
    print(1)
PY
)}"
vllm \
  --model "$MODEL" \
  --dtype bfloat16 \
  --max-model-len 131072 \
  --tensor-parallel-size "$TP" \
  --gpu-memory-utilization 0.98 \
  --max-num-seqs 4 \
  --enforce-eager
