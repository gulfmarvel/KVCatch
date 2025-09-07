import argparse, json, time, requests, os, statistics


def make_prompt(tokens: int) -> str:
    # Roughly 1 token per word for LLMs; overshoot is fine.
    words = ["lorem"] * tokens
    needle = "NEEDLE: QWERTY-SECRET-42"
    prefix = " ".join(words[: max(1, tokens // 2)])
    suffix = " ".join(words[max(1, tokens // 2) :])
    query = "\nIn the long text above, repeat EXACTLY the KEY after 'NEEDLE:'.\nAnswer:"
    return prefix + " " + needle + " " + suffix + query


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base-url", default="http://127.0.0.1:8000/v1")
    ap.add_argument("--model", default="served-model")
    ap.add_argument("--ctx", type=int, default=131072)
    ap.add_argument("--new", type=int, default=64)
    ap.add_argument("--n", type=int, default=10)
    ap.add_argument("--out", default="results/runs/vllm_eval.jsonl")
    args = ap.parse_args()

    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    url = f"{args.base_url}/completions"
    headers = {"Content-Type": "application/json"}
    # Leave headroom for generation to avoid 400 due to context overflow
    headroom = max(1, args.new + 1)
    ctx_eff = max(1, args.ctx - headroom)
    prompt = make_prompt(ctx_eff)

    latencies = []
    toks_s = []
    for i in range(args.n):
        payload = {
            "model": args.model,
            "prompt": prompt,
            "max_tokens": args.new,
            "temperature": 0.0,
            "stream": False,
        }
        t0 = time.time()
        r = requests.post(url, headers=headers, json=payload, timeout=600)
        t1 = time.time()
        r.raise_for_status()
        data = r.json()
        lat = t1 - t0
        gen = data["choices"][0]["text"]
        tokens = len(gen.split())
        toks_s.append(tokens / lat if lat > 0 else 0.0)
        latencies.append(lat)
        row = {"latency_s": lat, "tokens": tokens, "tok_s": toks_s[-1]}
        with open(args.out, "a") as f:
            f.write(json.dumps(row) + "\n")
        print(i + 1, row)

    def pct(x, p):
        return statistics.quantiles(sorted(x), n=100)[p - 1] if x else None

    summary = {
        "ctx": args.ctx,
        "new": args.new,
        "n": args.n,
        "p50_latency_s": statistics.median(latencies),
        "p99_latency_s": pct(latencies, 99),
        "p50_tok_s": statistics.median(toks_s),
        "p99_tok_s": pct(toks_s, 99),
    }
    print("Summary:", summary)


if __name__ == "__main__":
    main()
