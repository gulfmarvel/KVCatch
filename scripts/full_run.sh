#!/usr/bin/env bash
set -Eeuo pipefail

TS="$(date -u +%Y%m%dT%H%M%SZ)"
LOG_DIR="logs"
LOG_FILE="$LOG_DIR/full_run_${TS}.log"
mkdir -p "$LOG_DIR" results/runs results/tables paper/figs

exec > >(tee -a "$LOG_FILE") 2>&1
PS4='+ $(date -u +%H:%M:%S) [${BASH_SOURCE##*/}:${LINENO}] '
set -x

STEP() { echo; echo "==== [$(date -u +%H:%M:%S)] STEP: $*"; }

STEP "Hardware report"
python3 scripts/hw_report.py || true

STEP "Auto-configure sweeps for this GPU"
python3 scripts/auto_configure.py

STEP "Create and activate venv; install deps"
bash scripts/setup_env.sh
source ~/kvuniv/bin/activate

export HF_HOME="$PWD/.cache/huggingface"
export HUGGINGFACE_HUB_CACHE="$HF_HOME/hub"
export TRANSFORMERS_CACHE="$HF_HOME/transformers"
export CUDA_DEVICE_MAX_CONNECTIONS=1
export PYTORCH_CUDA_ALLOC_CONF=max_split_size_mb:128,expandable_segments:True
export PYTHONPATH="$PWD:${PYTHONPATH:-}"
mkdir -p "$HUGGINGFACE_HUB_CACHE" "$TRANSFORMERS_CACHE"

STEP "Post-env test: verify critical Python packages and BF16"
python - <<'PY'
import sys
print('Python', sys.version)
try:
    import torch, transformers
    print('Transformers', transformers.__version__)
    print('Torch', torch.__version__, 'CUDA', torch.version.cuda, 'CUDA avail', torch.cuda.is_available())
    if torch.cuda.is_available():
        print('Device 0:', torch.cuda.get_device_name(0))
        print('BF16 supported:', torch.cuda.is_bf16_supported())
except Exception as e:
    raise SystemExit(f'post-env test failed: {e}')
PY

STEP "Resolve model IDs from configs/models.yaml"
LLAMA_MODEL="$(python - <<'PY'
import yaml; print(yaml.safe_load(open('configs/models.yaml'))['mha_model']['id'])
PY
)"
export LLAMA_MODEL
QWEN_MODEL="$(python - <<'PY'
import yaml; print(yaml.safe_load(open('configs/models.yaml'))['gqa_model']['id'])
PY
)"
export QWEN_MODEL
echo "Using LLAMA_MODEL=$LLAMA_MODEL"
echo "Using QWEN_MODEL=$QWEN_MODEL"

STEP "Pull base models to cache"
python scripts/pull_models.py || true

STEP "Post-pull test: quick load with trust_remote_code"
python - <<'PY'
import os
from transformers import AutoTokenizer
for m in [os.environ.get('LLAMA_MODEL'), os.environ.get('QWEN_MODEL')]:
    if not m: continue
    tok = AutoTokenizer.from_pretrained(m, trust_remote_code=True)
    _ = tok('hello world')
print('Tokenizers OK')
PY

STEP "Sanity: Llama Needle (auto ctx <= model limit)"
LLAMA_CTX=$(python - <<'PY'
from transformers import AutoConfig
import os
m=os.environ['LLAMA_MODEL']
cfg=AutoConfig.from_pretrained(m, trust_remote_code=True)
print(getattr(cfg,'max_position_embeddings',2048))
PY
)
python scripts/eval_longcontext.py --model "$LLAMA_MODEL" --arch llama --ctx "$LLAMA_CTX" --out results/runs/needle_llama.jsonl

STEP "Check Llama sanity output"
python - <<'PY'
import json
ln = open('results/runs/needle_llama.jsonl').read().strip().splitlines()[-1]
row = json.loads(ln)
assert 'hit' in row and 'elapsed_s' in row, 'missing fields'
print('Llama sanity last row:', row)
PY

STEP "Sanity: Qwen Needle (<= 64k or model limit)"
QWEN_CTX=$(python - <<'PY'
from transformers import AutoConfig
import os
m=os.environ['QWEN_MODEL']
cfg=AutoConfig.from_pretrained(m, trust_remote_code=True)
mx=getattr(cfg,'max_position_embeddings',32768)
print(min(mx, 32768))
PY
)
python scripts/eval_longcontext.py --model "$QWEN_MODEL" --arch qwen --ctx "$QWEN_CTX" --out results/runs/needle_qwen.jsonl

STEP "Check Qwen sanity output"
python - <<'PY'
import json
ln = open('results/runs/needle_qwen.jsonl').read().strip().splitlines()[-1]
row = json.loads(ln)
assert 'hit' in row and 'elapsed_s' in row, 'missing fields'
print('Qwen sanity last row:', row)
PY

STEP "Run sweeps (auto-configured caps)"
python scripts/run_sweep.py --arch llama --sweeps configs/sweeps.auto.yaml --out results/runs/sweep.jsonl
python scripts/run_sweep.py --arch qwen  --sweeps configs/sweeps.auto.yaml --out results/runs/sweep.jsonl

STEP "Verify sweep log exists and non-empty"
python - <<'PY'
import os
sz = os.path.getsize('results/runs/sweep.jsonl')
assert sz > 0, 'sweep.jsonl is empty'
print('sweep.jsonl size bytes:', sz)
PY

STEP "Aggregate and plot"
python scripts/agg_results.py results/runs/sweep.jsonl
python scripts/plot_results.py

STEP "Verify artifacts: CSV and at least one figure"
python - <<'PY'
import os, glob
assert os.path.exists('results/tables/summary.csv'), 'summary.csv missing'
figs = glob.glob('paper/figs/*.png')
assert len(figs) > 0, 'no figures generated'
print('Artifacts OK:', 'results/tables/summary.csv', figs[:3])
PY

STEP "Done"
echo "Log: $LOG_FILE"
