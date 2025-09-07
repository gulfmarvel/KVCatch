#!/usr/bin/env python
import argparse, os, json

def rouge_l_score(pred: str, ref: str) -> float:
    from rouge_score import rouge_scorer
    sc = rouge_scorer.RougeScorer(['rougeL'], use_stemmer=True)
    s = sc.score(ref, pred)
    return float(s['rougeL'].fmeasure)

def hf_cnndm(ctx: int, limit: int, model_id: str, dtype: str, out: str, prefill_chunk: int = 4096):
    import datasets, torch
    from transformers import AutoTokenizer, AutoModelForCausalLM
    ds = datasets.load_dataset("cnn_dailymail", "3.0.0", split=f"validation[:{limit}]")
    tok = AutoTokenizer.from_pretrained(model_id, trust_remote_code=True)
    mdl = AutoModelForCausalLM.from_pretrained(model_id, torch_dtype=getattr(torch, dtype), trust_remote_code=True, device_map="auto")
    os.makedirs(os.path.dirname(out), exist_ok=True)
    rows = []
    for ex in ds:
        article = ex.get("article") or ""
        ref = ex.get("highlights") or ""
        words = article.split()
        # Context cap in words approximates tokens; suitable for quick proxy
        text_ctx = " ".join(words[:ctx])
        prompt = text_ctx + "\nSummarize the above article in one paragraph.\nSummary:"
        enc = tok(prompt, return_tensors="pt")
        input_ids = enc["input_ids"].to("cuda")
        with torch.inference_mode():
            # Chunked prefill to avoid OOM
            cache = None
            pos = 0
            while pos < input_ids.shape[1]:
                step_ids = input_ids[:, pos: pos + prefill_chunk]
                outp = mdl(input_ids=step_ids, use_cache=True, past_key_values=cache, return_dict=True)
                cache = outp.past_key_values
                pos += step_ids.shape[1]
            # Greedy decode 128 new tokens
            cur = input_ids[:, -1:]
            gen_tokens = []
            for _ in range(128):
                outp = mdl(input_ids=cur, use_cache=True, past_key_values=cache, return_dict=True)
                cache = outp.past_key_values
                next_id = outp.logits[:, -1, :].argmax(dim=-1)
                gen_tokens.append(next_id)
                cur = next_id.view(1, 1)
        if gen_tokens:
            import torch as _torch
            gen_ids = _torch.stack(gen_tokens, dim=1)
            pred = tok.decode(gen_ids[0].tolist(), skip_special_tokens=True)
        else:
            pred = ""
        r = rouge_l_score(pred, ref)
        rows.append(r)
    score = sum(rows)/len(rows) if rows else float("nan")
    row = {"backend":"hf","model":model_id,"ctx":ctx,"limit":len(rows),"rougeL":score}
    with open(out,"a") as f: f.write(json.dumps(row)+"\n")
    print(row)

def vllm_cnndm(ctx: int, limit: int, base_url: str, served: str, out: str):
    import datasets, requests
    ds = datasets.load_dataset("cnn_dailymail", "3.0.0", split=f"validation[:{limit}]")
    url = f"{base_url.rstrip('/')}/completions"
    os.makedirs(os.path.dirname(out), exist_ok=True)
    rows = []
    for ex in ds:
        article = ex.get("article") or ""
        ref = ex.get("highlights") or ""
        words = article.split()
        text_ctx = " ".join(words[:ctx])
        prompt = text_ctx + "\nSummarize the above article in one paragraph.\nSummary:"
        r = requests.post(url, json={"model":served, "prompt":prompt, "max_tokens":128, "temperature":0.0}, timeout=600)
        r.raise_for_status()
        pred = r.json()["choices"][0]["text"]
        rows.append(rouge_l_score(pred, ref))
    score = sum(rows)/len(rows) if rows else float("nan")
    row = {"backend":"vllm","model":served,"ctx":ctx,"limit":len(rows),"rougeL":score}
    with open(out,"a") as f: f.write(json.dumps(row)+"\n")
    print(row)

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--backend", choices=["hf","vllm"], required=True)
    ap.add_argument("--ctx", type=int, default=65536)
    ap.add_argument("--limit", type=int, default=16)
    ap.add_argument("--out", default="results/runs/cnndm.jsonl")
    ap.add_argument("--model", default="Qwen/Qwen2.5-7B")
    ap.add_argument("--dtype", default="bfloat16")
    ap.add_argument("--base-url", default="http://127.0.0.1:8000/v1")
    ap.add_argument("--served", default="served-model")
    ap.add_argument("--prefill_chunk", type=int, default=4096)
    args = ap.parse_args()

    if args.backend == "hf":
        hf_cnndm(args.ctx, args.limit, args.model, args.dtype, args.out, args.prefill_chunk)
    else:
        vllm_cnndm(args.ctx, args.limit, args.base_url, args.served, args.out)

if __name__ == "__main__":
    main()
