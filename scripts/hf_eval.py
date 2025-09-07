import argparse, json, os, time
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from src.kv_bytes import estimate_kv_bytes_per_token
from src.patchers.llama_patch import patch_llama_attention
from src.patchers.qwen_patch import patch_qwen_attention


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--arch", choices=["llama","qwen"], default="qwen")
    ap.add_argument("--dtype", default="bfloat16")
    ap.add_argument("--ctx", type=int, default=65536)
    ap.add_argument("--new", type=int, default=64)
    ap.add_argument("--n", type=int, default=10)
    ap.add_argument("--attn", default="flash_attention_2", choices=["auto","sdpa","flash_attention_2"], help="Attention implementation hint")
    ap.add_argument("--out", default="results/runs/hf_eval.jsonl")
    ap.add_argument("--prefill_chunk", type=int, default=2048, help="Chunk size for prefill to avoid OOM at very long ctx; set 0 to use generate() full-pass")
    args = ap.parse_args()
    os.makedirs(os.path.dirname(args.out), exist_ok=True)

    # Load once
    ctx_eff = max(1, args.ctx - (args.new + 1))
    torch.backends.cuda.matmul.allow_tf32 = True
    # Optional emergency memory fallback (enable by setting KVU_EMERGENCY=1)
    try:
        if os.getenv("KVU_EMERGENCY", "0") == "1":
            import torch as _torch
            props = _torch.cuda.get_device_properties(0)
            total = props.total_memory
            used = _torch.cuda.memory_allocated()
            pressure = used / max(1, total)
            if pressure > 0.80:
                # Prefer Qwen knobs if present; else LLaMA knobs
                if os.getenv("KVU_QWEN_STREAM_WINDOW") is not None:
                    r = min(0.9, float(os.getenv("KVU_QWEN_STREAM_RATIO", "0.5")) * 1.5)
                    w = max(1024, int(os.getenv("KVU_QWEN_STREAM_WINDOW", "4096")) // 2)
                    os.environ["KVU_QWEN_STREAM_RATIO"] = str(r)
                    os.environ["KVU_QWEN_STREAM_WINDOW"] = str(w)
                    print(f"[EMERGENCY] Qwen streaming adjusted: ratio={r}, window={w}")
                elif os.getenv("KVU_LLAMA_STREAM_WINDOW") is not None:
                    r = min(0.9, float(os.getenv("KVU_LLAMA_STREAM_RATIO", "0.5")) * 1.5)
                    w = max(1024, int(os.getenv("KVU_LLAMA_STREAM_WINDOW", "4096")) // 2)
                    os.environ["KVU_LLAMA_STREAM_RATIO"] = str(r)
                    os.environ["KVU_LLAMA_STREAM_WINDOW"] = str(w)
                    print(f"[EMERGENCY] LLaMA streaming adjusted: ratio={r}, window={w}")
    except Exception:
        pass
    tok = AutoTokenizer.from_pretrained(args.model, trust_remote_code=True)
    # Try to request a specific attention implementation when supported
    from_kwargs = dict(
        trust_remote_code=True,
        torch_dtype=getattr(torch, args.dtype),
        device_map="auto",
    )
    if args.attn != "auto":
        from_kwargs["attn_implementation"] = args.attn
    mdl = AutoModelForCausalLM.from_pretrained(args.model, **from_kwargs)
    if args.arch == "llama":
        mdl, _ = patch_llama_attention(mdl, dim_z=256)
    else:
        mdl, _ = patch_qwen_attention(mdl, dim_z=256)

    needle = "NEEDLE: QWERTY-SECRET-42"
    # build prompt
    words = ["lorem"] * ctx_eff
    half = max(1, ctx_eff // 2)
    text = " ".join(words[:half]) + " " + needle + " " + " ".join(words[half:])
    query = "\nIn the long text above, repeat EXACTLY the KEY after 'NEEDLE:'.\nAnswer:"
    prompt = text + query

    # Estimate bytes/token for KV; account for Qwen streaming window if configured
    try:
        num_layers = getattr(mdl.config, "num_hidden_layers", 32)
        num_kv_heads = getattr(mdl.config, "num_key_value_heads", getattr(mdl.config, "num_attention_heads", 32))
        num_heads = getattr(mdl.config, "num_attention_heads", num_kv_heads)
        head_dim = getattr(mdl.config, "hidden_size", 4096) // max(1, num_heads)
        # defaults: full-history KV (no windowing)
        dtype_bytes = 2  # bf16
        # streaming knobs (only effective for 'qwen' when patcher slices KV groups)
        try:
            stream_w = int(os.getenv("KVU_QWEN_STREAM_WINDOW", "0"))
        except Exception:
            stream_w = 0
        try:
            stream_ratio = float(os.getenv("KVU_QWEN_STREAM_RATIO", "0.0"))
        except Exception:
            stream_ratio = 0.0
        T = ctx_eff
        if args.arch == "qwen" and stream_w > 0 and stream_ratio > 0.0:
            S = max(1, int(round(num_kv_heads * stream_ratio)))
            R = max(0, num_kv_heads - S)
            eff = R + S * (min(T, stream_w) / float(T))
            bytes_per_tok = int(num_layers * head_dim * 2 * dtype_bytes * eff)
        elif args.arch == "llama":
            try:
                llama_w = int(os.getenv("KVU_LLAMA_STREAM_WINDOW", "0"))
            except Exception:
                llama_w = 0
            try:
                llama_ratio = float(os.getenv("KVU_LLAMA_STREAM_RATIO", "0.0"))
            except Exception:
                llama_ratio = 0.0
            if llama_w > 0 and llama_ratio > 0.0:
                S = max(1, int(round(num_kv_heads * llama_ratio)))
                R = max(0, num_kv_heads - S)
                eff = R + S * (min(T, llama_w) / float(T))
                bytes_per_tok = int(num_layers * head_dim * 2 * dtype_bytes * eff)
            else:
                bytes_per_tok = int(num_layers * num_kv_heads * head_dim * 2 * dtype_bytes)
        else:
            # full history per KV group
            bytes_per_tok = int(num_layers * num_kv_heads * head_dim * 2 * dtype_bytes)
    except Exception:
        bytes_per_tok = None

    latencies = []
    for i in range(args.n):
        enc = tok(prompt, return_tensors="pt", truncation=True, max_length=ctx_eff)
        input_ids = enc["input_ids"].to("cuda")
        torch.cuda.reset_peak_memory_stats()
        mdl.eval()
        with torch.no_grad():
            if int(args.prefill_chunk) <= 0:
                # Full-pass generate() path (fallback for models with custom cache behavior)
                t0 = time.time()
                gen = mdl.generate(input_ids=input_ids, max_new_tokens=args.new, do_sample=False)
                lat = time.time() - t0
                out = tok.decode(gen[0, input_ids.shape[1]:], skip_special_tokens=True)
            else:
                attn_chunk = max(1, int(args.prefill_chunk))
                # Prefill in chunks to avoid huge logits tensors
                past = None
                seqlen = input_ids.shape[1]
                pos = 0
                while pos < seqlen:
                    step_ids = input_ids[:, pos : min(seqlen, pos + attn_chunk)]
                    _t0 = time.time() if pos == 0 else None
                    out_prefill = mdl(input_ids=step_ids, use_cache=True, past_key_values=past, return_dict=True)
                    past = out_prefill.past_key_values
                    pos += step_ids.shape[1]
                    if _t0 is not None:
                        t0 = _t0  # mark latency start at first compute
                # Greedy decode new tokens using cache
                cur = input_ids[:, -1:]
                generated = []
                for _ in range(args.new):
                    out_step = mdl(input_ids=cur, use_cache=True, past_key_values=past, return_dict=True)
                    past = out_step.past_key_values
                    next_id = out_step.logits[:, -1, :].argmax(dim=-1)
                    generated.append(next_id)
                    cur = next_id.view(1, 1)
                lat = time.time() - t0
                if generated:
                    gen_ids = torch.stack(generated, dim=1)  # [1, new]
                    out = tok.decode(gen_ids[0].tolist(), skip_special_tokens=True)
                else:
                    out = ""
        # capture K-only ratio if set
        import os as _os
        konly_ratio = _os.environ.get("KVU_KONLY_RATIO")
        try:
            konly_ratio = float(konly_ratio) if konly_ratio is not None else None
        except Exception:
            konly_ratio = None

        row = {
            "model": args.model,
            "arch": args.arch,
            "ctx": args.ctx,
            "new": args.new,
            "elapsed_s": lat,
            "tok_s": (args.new / lat) if lat > 0 else None,
            "bytes_per_tok": bytes_per_tok,
            "konly_ratio": konly_ratio,
            "hit": int("QWERTY-SECRET-42" in out),
            "output": out[:128],
        }
        print(i + 1, row)
        with open(args.out, "a") as f:
            f.write(json.dumps(row) + "\n")
        latencies.append(lat)


if __name__ == "__main__":
    main()
