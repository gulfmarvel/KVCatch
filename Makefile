.PHONY: env sanity pull sweep agg plot paper

env:
	bash scripts/setup_env.sh

sanity:
	python scripts/eval_longcontext.py --model meta-llama/Meta-Llama-3.1-8B --arch llama --ctx 65536

pull:
	python scripts/pull_models.py

sweep:
	python scripts/run_sweep.py --arch llama
	python scripts/run_sweep.py --arch qwen

agg:
	python scripts/agg_results.py results/runs/sweep.jsonl

plot:
	python scripts/plot_results.py

paper:
	cd paper && latexmk -pdf main.tex

.PHONY: vllm-env vllm-serve vllm-64k vllm-131k hf-64k hf-131k konly ablate pareto pg19-hf pg19-vllm booksum-hf booksum-vllm

vllm-env:
	bash scripts/setup_vllm_env.sh

vllm-serve:
	bash scripts/run_vllm_server_mamba.sh Qwen/Qwen2.5-7B

vllm-64k:
	python scripts/vllm_eval.py --base-url http://127.0.0.1:8000/v1 --model served-model --ctx 65536 --new 64 --n 10 --out results/runs/vllm_qwen_64k.jsonl

vllm-131k:
	python scripts/vllm_eval.py --base-url http://127.0.0.1:8000/v1 --model served-model --ctx 131000 --new 64 --n 10 --out results/runs/vllm_qwen_131k.jsonl

hf-64k:
	PYTHONPATH=$(PWD):$$PYTHONPATH python scripts/hf_eval.py --model Qwen/Qwen2.5-7B --arch qwen --ctx 65536 --new 64 --n 10 --out results/runs/hf_qwen_64k_modelres.jsonl

hf-131k:
	bash scripts/run_hf_131k_subprocess.sh

pg19-hf:
	PYTHONPATH=$(PWD):$$PYTHONPATH python scripts/eval_pg19.py --backend hf --model Qwen/Qwen2.5-7B --ctx 65536 --cont 128 --limit 16 --out results/runs/pg19.jsonl

pg19-vllm:
	python scripts/eval_pg19.py --backend vllm --base-url http://127.0.0.1:8000/v1 --served served-model --ctx 65536 --cont 128 --limit 16 --out results/runs/pg19.jsonl

booksum-hf:
	PYTHONPATH=$(PWD):$$PYTHONPATH python scripts/eval_booksum.py --backend hf --model Qwen/Qwen2.5-7B --ctx 65536 --limit 8 --out results/runs/booksum.jsonl

booksum-vllm:
	python scripts/eval_booksum.py --backend vllm --base-url http://127.0.0.1:8000/v1 --served served-model --ctx 65536 --limit 8 --out results/runs/booksum.jsonl

konly:
	PYTHONPATH=$(PWD):$$PYTHONPATH python scripts/run_konly_ablation.py --model TinyLlama/TinyLlama-1.1B-Chat-v1.0 --ctx 2048 --new 64 --n 5 --ratios 0.0,0.25,0.5,0.75 --out results/runs/konly_ablation.jsonl
