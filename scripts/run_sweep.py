import argparse, yaml, json, os, time
import torch
from transformers import AutoTokenizer, AutoModelForCausalLM
from src.patchers.llama_patch import patch_llama_attention
from src.patchers.qwen_patch import patch_qwen_attention
from src.kv_bytes import gpu_mem_bytes, estimate_kv_bytes_per_token
from src.controller import pick_mode, update_beta


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", default="configs/models.yaml")
    ap.add_argument("--sweeps", default="configs/sweeps.yaml")
    ap.add_argument("--arch", choices=["llama","qwen"], default="llama")
    ap.add_argument("--out", default="results/runs/sweep.jsonl")
    args = ap.parse_args()
    os.makedirs(os.path.dirname(args.out), exist_ok=True)

    M = yaml.safe_load(open(args.models))
    S = yaml.safe_load(open(args.sweeps))
    mkey = "mha_model" if args.arch == "llama" else "gqa_model"
    model_id = M[mkey]["id"]; dtype = M[mkey]["dtype"]

    tok = AutoTokenizer.from_pretrained(model_id, trust_remote_code=True)
    model = AutoModelForCausalLM.from_pretrained(model_id, torch_dtype=getattr(torch, dtype), trust_remote_code=True, device_map="auto")

    if args.arch == "llama":
        model, kvu = patch_llama_attention(model, dim_z=256)
    else:
        model, kvu = patch_qwen_attention(model, dim_z=256)

    max_len = getattr(model.config, "max_position_embeddings", 8192)
    safe_max = min(max_len, 8192)

    beta = 0.0
    # Rough bytes/token estimator for reporting
    num_layers = getattr(model.config, "num_hidden_layers", 32)
    num_kv_heads = getattr(model.config, "num_key_value_heads", getattr(model.config, "num_attention_heads", 32))
    head_dim = getattr(model.config, "hidden_size", 4096) // getattr(model.config, "num_attention_heads", 32)
    bpt = estimate_kv_bytes_per_token(num_layers, num_kv_heads, head_dim, dtype_bits=16)

    for ctx in S["contexts"]:
        ctx_eff = min(ctx, safe_max)
        for cap in S["kv_caps_bytes"]:
            errors = {"EXACT":0.0, "K_ONLY":0.5, "PROTO":0.7, "LANDMARK":0.9, "REMAT":1.1, "EVICT":5.0}
            bytes_ = {"EXACT":1.0, "K_ONLY":0.5, "PROTO":0.3, "LANDMARK":0.2, "REMAT":0.1, "EVICT":0.0}
            mode = pick_mode(errors, bytes_, beta)

            prompt = " ".join(["lorem"] * max(1, ctx_eff - 50)) + "\nQuestion: say 'ok'\nAnswer:"
            inputs = tok(prompt, return_tensors="pt", truncation=True, max_length=ctx_eff).to("cuda")
            torch.cuda.reset_peak_memory_stats()
            t0 = time.time()
            out = model.generate(**inputs, max_new_tokens=32, do_sample=False)
            elapsed = time.time()-t0
            mem = gpu_mem_bytes()
            peak = torch.cuda.max_memory_allocated() if torch.cuda.is_available() else mem
            bytes_per_tok = bpt(1)
            toks = 32
            tok_s = toks / elapsed if elapsed > 0 else None
            row = {
                "model": model_id,
                "arch": args.arch,
                "ctx": ctx_eff,
                "capB": cap,
                "mode": mode,
                "elapsed_s": elapsed,
                "tok_s": tok_s,
                "gpu_mem": int(mem),
                "peak_mem": int(peak),
                "bytes_per_tok": int(bytes_per_tok),
            }
            with open(args.out, "a") as f:
                f.write(json.dumps(row)+"\n")

            beta = update_beta(beta, mem, cap, eta=1e-6)


if __name__ == "__main__":
    main()
