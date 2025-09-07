#!/usr/bin/env python
import argparse, os, json, subprocess, sys


def run_one(model: str, ctx: int, new: int, ratio: float, n: int, out: str):
    env = os.environ.copy()
    env["KVU_KONLY_RATIO"] = str(ratio)
    args = [sys.executable, "scripts/hf_eval.py", "--model", model, "--arch", "llama", "--ctx", str(ctx), "--new", str(new), "--n", str(n), "--out", out]
    subprocess.check_call(args, env=env)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="TinyLlama/TinyLlama-1.1B-Chat-v1.0")
    ap.add_argument("--ctx", type=int, default=65536)
    ap.add_argument("--new", type=int, default=64)
    ap.add_argument("--n", type=int, default=10)
    ap.add_argument("--ratios", default="0.0,0.25,0.5,0.75")
    ap.add_argument("--out", default="results/runs/konly_ablation.jsonl")
    args = ap.parse_args()
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    for r in [float(x) for x in args.ratios.split(",")]:
        print(f"[K-ONLY] ratio={r}")
        run_one(args.model, args.ctx, args.new, r, args.n, args.out)


if __name__ == "__main__":
    main()

