import argparse, json, time, os
from src.benchmarks.needle_long import run_needle


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--dtype", default="bfloat16")
    ap.add_argument("--ctx", type=int, default=131072)
    ap.add_argument("--arch", choices=["llama","qwen"], default="llama")
    ap.add_argument("--out", default="results/runs/needle.jsonl")
    ap.add_argument("--new", type=int, default=8)
    args = ap.parse_args()
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    t0 = time.time()
    # Ensure we leave headroom for generation
    ctx_eff = max(1, args.ctx - (args.new + 1))
    r = run_needle(args.model, dtype=args.dtype, ctx_len=ctx_eff, use_llama=(args.arch=="llama"))
    r["model"] = args.model; r["ctx"] = args.ctx; r["dtype"] = args.dtype; r["elapsed_s"] = time.time()-t0
    r["new_tokens"] = args.new
    with open(args.out, "a") as f: f.write(json.dumps(r)+"\n")
    print(r)


if __name__ == "__main__":
    main()
