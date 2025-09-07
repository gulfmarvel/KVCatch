#!/usr/bin/env python
import argparse, os, json, math
from typing import List


def hf_pg19(ctx: int, cont: int, limit: int, model_id: str, dtype: str, out: str):
    import datasets, torch
    from transformers import AutoTokenizer, AutoModelForCausalLM

    ds = datasets.load_dataset("pg19", split=f"validation[:{limit}]")
    tok = AutoTokenizer.from_pretrained(model_id, trust_remote_code=True)
    mdl = AutoModelForCausalLM.from_pretrained(model_id, torch_dtype=getattr(torch, dtype), trust_remote_code=True, device_map="auto")
    os.makedirs(os.path.dirname(out), exist_ok=True)
    losses = []
    for ex in ds:
        text = ex["text"]
        ids = tok(text, return_tensors="pt").input_ids[0]
        if len(ids) < ctx + cont + 1:
            continue
        ctx_ids = ids[:ctx]
        cont_ids = ids[ctx:ctx+cont]
        # Build input: context + continuation; compute loss only on continuation
        inp = torch.cat([ctx_ids, cont_ids]).unsqueeze(0).to("cuda")
        labels = torch.full_like(inp, -100)
        labels[:, -cont:] = inp[:, -cont:]
        with torch.inference_mode():
            outp = mdl(input_ids=inp, labels=labels)
            loss = float(outp.loss.detach().cpu())
        losses.append(loss)
    ppl = math.exp(sum(losses)/len(losses)) if losses else float("nan")
    row = {"backend":"hf","model":model_id,"ctx":ctx,"cont":cont,"limit":limit,"ppl":ppl}
    with open(out,"a") as f: f.write(json.dumps(row)+"\n")
    print(row)


def vllm_pg19(ctx: int, cont: int, limit: int, base_url: str, served: str, out: str):
    import datasets, requests
    # vLLM OpenAI compat supports logprobs in some versions; try and fallback to approximation
    ds = datasets.load_dataset("pg19", split=f"validation[:{limit}]")
    os.makedirs(os.path.dirname(out), exist_ok=True)
    url = f"{base_url.rstrip('/')}/completions"
    rows = 0
    import math
    nlls = []
    for ex in ds:
        text = ex["text"]
        words = text.split()
        if len(words) < ctx + cont + 1:
            continue
        ctx_text = " ".join(words[:ctx])
        # Ask for logprobs if supported
        payload = {"model": served, "prompt": ctx_text, "max_tokens": cont, "temperature": 0.0, "logprobs": 1}
        r = requests.post(url, json=payload, timeout=600)
        r.raise_for_status()
        data = r.json()
        try:
            toks = data["choices"][0]["logprobs"]["tokens"]
            lps = data["choices"][0]["logprobs"]["token_logprobs"]
            if lps and all(lp is not None for lp in lps):
                nll = -sum(lps)
                nlls.append(nll)
                rows += 1
        except Exception:
            # Fallback: cannot compute logprobs; skip
            pass
    # Approximate perplexity over generated continuation
    ppl = math.exp(sum(nlls)/len(nlls)) if nlls else float("nan")
    row = {"backend":"vllm","model":served,"ctx":ctx,"cont":cont,"limit":rows,"ppl":ppl}
    with open(out,"a") as f: f.write(json.dumps(row)+"\n")
    print(row)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--backend", choices=["hf","vllm"], required=True)
    ap.add_argument("--ctx", type=int, default=65536)
    ap.add_argument("--cont", type=int, default=128)
    ap.add_argument("--limit", type=int, default=32)
    ap.add_argument("--out", default="results/runs/pg19.jsonl")
    # HF
    ap.add_argument("--model", default="Qwen/Qwen2.5-7B")
    ap.add_argument("--dtype", default="bfloat16")
    # vLLM
    ap.add_argument("--base-url", default="http://127.0.0.1:8000/v1")
    ap.add_argument("--served", default="served-model")
    args = ap.parse_args()

    if args.backend == "hf":
        hf_pg19(args.ctx, args.cont, args.limit, args.model, args.dtype, args.out)
    else:
        vllm_pg19(args.ctx, args.cont, args.limit, args.base_url, args.served, args.out)


if __name__ == "__main__":
    main()

