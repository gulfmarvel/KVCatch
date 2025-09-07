#!/usr/bin/env bash
set -euo pipefail
source ~/kvuniv/bin/activate
export PYTHONPATH="$(pwd):${PYTHONPATH:-}"
# Reduce fragmentation and improve stability at very long ctx
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True,max_split_size_mb:128

OUT="results/runs/hf_qwen_131k_modelres.jsonl"
mkdir -p "$(dirname "$OUT")"
for i in $(seq 1 10); do
  echo "[HF 131k] Iter $i/10"
  python scripts/hf_eval.py \
    --model Qwen/Qwen2.5-7B \
    --arch qwen \
    --ctx 131000 \
    --new 64 \
    --attn flash_attention_2 \
    --n 1 \
    --out "$OUT"
done
echo "Wrote: $OUT"
