KVCatch — Long-Context KV Controller Experiments

This repository contains code and artifacts for long‑context experiments across Hugging Face and vLLM stacks, including:

- Universal KV controller (E = α·y_exact + (1−α)[(1−γ)L + γN]) with improved α features.
- Streaming KV policies for GQA (Qwen) and MHA (LLaMA) models to reduce KV bytes/token.
- Apples‑to‑apples latency baselines at 64k and ~131k on Qwen2.5‑7B.
- Batch‑scaling sweeps (HF and vLLM) to evaluate concurrency under pressure.
- Token‑capped quality runs (CNNDM ROUGE‑L) at 64k.

Key scripts
- scripts/hf_eval.py — long‑ctx harness with chunked prefill; logs per‑row latency/tok/s and bytes/token.
- scripts/vllm_eval.py — single‑client eval against a vLLM OpenAI API server.
- scripts/hf_batch_sweep.py — HF concurrency sweep (N workers) and summary JSON.
- scripts/vllm_batch_sweep.py — vLLM concurrency sweep and summary JSON.
- scripts/eval_cnndm_tokcap.py — token‑capped CNNDM summarization (ROUGE‑L) at long ctx.
- scripts/aggregate_and_plot.py — aggregates Pareto/batch tables and generates figures.

Patched modules
- src/kvuniversal.py — improved α (log‑recency, squared entropy, normalized gradient proxy).
- src/patchers/qwen_patch.py — KV‑group streaming windowing (GQA) + universal mixture.
- src/patchers/llama_patch.py — KV‑head streaming windowing (MHA) + universal mixture.

Results (examples)
- results/runs/hf_qwen64k_streamr_*_n10.jsonl — Qwen Pareto (64k), n=10 fresh files.
- results/runs/hf_llama64k_streamr_*_n10.jsonl — LLaMA Pareto (64k), n=10 fresh files.
- results/runs/vllm_batch_{64k,131k}.jsonl — vLLM batch sweeps.
- results/runs/cnndm_tokcap_*64k.jsonl — token‑capped ROUGE‑L at 64k.
- results/tables/*.csv — consolidated Pareto, batch, and latency CSVs.
- paper/figs/*.png — Pareto (Qwen/LLaMA), latency vs context, vLLM batch curves.

Notes
- Do not commit binary/virtual environments; use env/requirements.txt and setup scripts.
- vLLM server setup: scripts/setup_vllm_env.sh and scripts/run_vllm_server_mamba.sh.
- Emergency memory fallback (optional) is guarded in scripts/hf_eval.py (set KVU_EMERGENCY=1 if needed).

