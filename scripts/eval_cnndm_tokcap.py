#!/usr/bin/env python
import argparse, os, json, time

def rouge_l_score(pred: str, ref: str) -> float:
    from rouge_score import rouge_scorer
    sc = rouge_scorer.RougeScorer(['rougeL'], use_stemmer=True)
    s = sc.score(ref, pred)
    return float(s['rougeL'].fmeasure)

def hf_cnndm_tokcap(ctx_tokens: int, limit: int, model_id: str, dtype: str, prefill_chunk: int, out: str):
    import datasets, torch
    from transformers import AutoTokenizer, AutoModelForCausalLM
    ds = datasets.load_dataset("cnn_dailymail", "3.0.0", split=f"validation[:{limit}]")
    tok = AutoTokenizer.from_pretrained(model_id, trust_remote_code=True)
    mdl = AutoModelForCausalLM.from_pretrained(model_id, torch_dtype=getattr(torch, dtype), trust_remote_code=True, device_map="auto")
    # Ensure greedy config doesn't emit sampling warnings
    try:
        gc = mdl.generation_config
        gc.do_sample = False
        gc.temperature = None
        gc.top_p = None
    except Exception:
        pass
    os.makedirs(os.path.dirname(out), exist_ok=True)

    rows = []
    headroom = 129  # reserve space for 128 new tokens + 1
    cap = max(1, ctx_tokens - headroom)
    decode_new = 128
    for ex in ds:
        article = ex.get("article") or ""
        ref = ex.get("highlights") or ""
        prompt = article + "\nSummarize the above article in one paragraph.\nSummary:"
        enc = tok(prompt, return_tensors="pt", truncation=True, max_length=cap)
        input_ids = enc["input_ids"].to("cuda")
        mdl.eval()
        t0 = None
        with torch.no_grad():
            if prefill_chunk <= 0:
                t0 = t1 = time.time()
                gen = mdl.generate(input_ids=input_ids, max_new_tokens=decode_new, do_sample=False)
                t1 = time.time()
                pred = tok.decode(gen[0, input_ids.shape[1]:], skip_special_tokens=True)
            else:
                # chunked prefill
                attn_chunk = max(1, int(prefill_chunk))
                past = None
                seqlen = input_ids.shape[1]
                pos = 0
                while pos < seqlen:
                    step_ids = input_ids[:, pos: min(seqlen, pos + attn_chunk)]
                    _t0 = time.time() if pos == 0 else None
                    outp = mdl(input_ids=step_ids, use_cache=True, past_key_values=past, return_dict=True)
                    past = outp.past_key_values
                    pos += step_ids.shape[1]
                    if _t0 is not None:
                        t0 = _t0
                # greedy decode
                cur = input_ids[:, -1:]
                toks = []
                for _ in range(decode_new):
                    outp = mdl(input_ids=cur, use_cache=True, past_key_values=past, return_dict=True)
                    past = outp.past_key_values
                    next_id = outp.logits[:, -1, :].argmax(dim=-1)
                    toks.append(next_id)
                    cur = next_id.view(1, 1)
                t1 = time.time()
                if toks:
                    import torch as _torch
                    gen_ids = _torch.stack(toks, dim=1)
                    pred = tok.decode(gen_ids[0].tolist(), skip_special_tokens=True)
                else:
                    pred = ""
        r = rouge_l_score(pred, ref)
        rows.append(r)
        # write per-example row
        row_ex = {"backend":"hf","model":model_id,"ctx_tokens":ctx_tokens,
                  "example": len(rows), "rougeL": r}
        with open(out, "a") as f:
            f.write(json.dumps(row_ex)+"\n")
    score = sum(rows)/len(rows) if rows else float("nan")
    row = {"backend":"hf","model":model_id,"ctx_tokens":ctx_tokens,"limit":len(rows),"rougeL":score}
    with open(out,"a") as f: f.write(json.dumps(row)+"\n")
    print(row)

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ctx_tokens", type=int, default=65536)
    ap.add_argument("--limit", type=int, default=8)
    ap.add_argument("--out", default="results/runs/cnndm_tokcap.jsonl")
    ap.add_argument("--model", default="Qwen/Qwen2.5-7B")
    ap.add_argument("--dtype", default="bfloat16")
    ap.add_argument("--prefill_chunk", type=int, default=4096)
    args = ap.parse_args()

    hf_cnndm_tokcap(args.ctx_tokens, args.limit, args.model, args.dtype, args.prefill_chunk, args.out)

if __name__ == "__main__":
    main()
