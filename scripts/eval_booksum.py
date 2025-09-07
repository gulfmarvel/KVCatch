#!/usr/bin/env python
import argparse, os, json


def rouge_l_score(pred: str, ref: str) -> float:
    from rouge_score import rouge_scorer
    sc = rouge_scorer.RougeScorer(['rougeL'], use_stemmer=True)
    s = sc.score(ref, pred)
    return float(s['rougeL'].fmeasure)


def hf_booksum(ctx: int, limit: int, model_id: str, dtype: str, out: str):
    import datasets, torch
    from transformers import AutoTokenizer, AutoModelForCausalLM
    ds = datasets.load_dataset("booksum", "stories", split=f"validation[:{limit}]")
    tok = AutoTokenizer.from_pretrained(model_id, trust_remote_code=True)
    mdl = AutoModelForCausalLM.from_pretrained(model_id, torch_dtype=getattr(torch, dtype), trust_remote_code=True, device_map="auto")
    os.makedirs(os.path.dirname(out), exist_ok=True)
    rows = []
    for ex in ds:
        text = ex.get("text") or ex.get("story_text") or ""
        ref = ex.get("summary_text") or ex.get("summary") or ""
        words = text.split()
        text_ctx = " ".join(words[:ctx])
        prompt = text_ctx + "\nSummarize the above text in one paragraph.\nSummary:"
        inputs = tok(prompt, return_tensors="pt").to("cuda")
        with torch.inference_mode():
            gen = mdl.generate(**inputs, max_new_tokens=128, do_sample=False)
        pred = tok.decode(gen[0, inputs["input_ids"].shape[1]:], skip_special_tokens=True)
        r = rouge_l_score(pred, ref)
        rows.append(r)
    score = sum(rows)/len(rows) if rows else float("nan")
    row = {"backend":"hf","model":model_id,"ctx":ctx,"limit":len(rows),"rougeL":score}
    with open(out,"a") as f: f.write(json.dumps(row)+"\n")
    print(row)


def vllm_booksum(ctx: int, limit: int, base_url: str, served: str, out: str):
    import datasets, requests
    ds = datasets.load_dataset("booksum", "stories", split=f"validation[:{limit}]")
    url = f"{base_url.rstrip('/')}/completions"
    os.makedirs(os.path.dirname(out), exist_ok=True)
    rows = []
    for ex in ds:
        text = ex.get("text") or ex.get("story_text") or ""
        ref = ex.get("summary_text") or ex.get("summary") or ""
        words = text.split()
        text_ctx = " ".join(words[:ctx])
        prompt = text_ctx + "\nSummarize the above text in one paragraph.\nSummary:"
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
    ap.add_argument("--out", default="results/runs/booksum.jsonl")
    ap.add_argument("--model", default="Qwen/Qwen2.5-7B")
    ap.add_argument("--dtype", default="bfloat16")
    ap.add_argument("--base-url", default="http://127.0.0.1:8000/v1")
    ap.add_argument("--served", default="served-model")
    args = ap.parse_args()

    if args.backend == "hf":
        hf_booksum(args.ctx, args.limit, args.model, args.dtype, args.out)
    else:
        vllm_booksum(args.ctx, args.limit, args.base_url, args.served, args.out)


if __name__ == "__main__":
    main()

