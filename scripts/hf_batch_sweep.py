#!/usr/bin/env python
import argparse, os, subprocess, sys, time, json
from concurrent.futures import ThreadPoolExecutor, as_completed


def run_once(env, model, arch, ctx, new, out_path, attn, prefill_chunk):
    cmd = [
        sys.executable,
        "scripts/hf_eval.py",
        "--model", model,
        "--arch", arch,
        "--ctx", str(ctx),
        "--new", str(new),
        "--n", "1",
        "--attn", attn,
        "--prefill_chunk", str(prefill_chunk),
        "--out", out_path,
    ]
    t0 = time.time()
    try:
        p = subprocess.run(cmd, env=env, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
        dt = time.time() - t0
        ok = p.returncode == 0
        return ok, dt, p.stdout.strip(), p.stderr.strip()
    except Exception as e:
        return False, time.time() - t0, "", str(e)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--arch", choices=["llama","qwen"], default="qwen")
    ap.add_argument("--ctx", type=int, default=65536)
    ap.add_argument("--new", type=int, default=64)
    ap.add_argument("--concurrency", default="1,2,4")
    ap.add_argument("--attn", default="auto")
    ap.add_argument("--prefill_chunk", type=int, default=4096)
    ap.add_argument("--stream_window", type=int, default=0)
    ap.add_argument("--stream_ratio", type=float, default=0.0)
    ap.add_argument("--out_prefix", default="results/runs/hf_batch")
    args = ap.parse_args()

    conc_list = [int(x) for x in args.concurrency.split(",")]
    base_env = os.environ.copy()
    base_env["PYTHONPATH"] = f"{os.getcwd()}:{base_env.get('PYTHONPATH','')}"
    # Apply streaming policy knobs
    if args.arch == "qwen":
        if args.stream_window > 0:
            base_env["KVU_QWEN_STREAM_WINDOW"] = str(args.stream_window)
        if args.stream_ratio > 0:
            base_env["KVU_QWEN_STREAM_RATIO"] = str(args.stream_ratio)
    else:
        if args.stream_window > 0:
            base_env["KVU_LLAMA_STREAM_WINDOW"] = str(args.stream_window)
        if args.stream_ratio > 0:
            base_env["KVU_LLAMA_STREAM_RATIO"] = str(args.stream_ratio)

    results = []
    for N in conc_list:
        out_path = f"{args.out_prefix}_{args.arch}_{N}.jsonl"
        futures = []
        with ThreadPoolExecutor(max_workers=N) as ex:
            for i in range(N):
                futures.append(ex.submit(run_once, base_env, args.model, args.arch, args.ctx, args.new, out_path, args.attn, args.prefill_chunk))
            oks = 0
            dts = []
            for fut in as_completed(futures):
                ok, dt, so, se = fut.result()
                if ok:
                    oks += 1
                dts.append(dt)
        record = {"N": N, "ok": oks, "total": N, "avg_wall_s": sum(dts)/len(dts) if dts else None}
        print(record)
        results.append(record)
    print(json.dumps({"runs": results}, indent=2))


if __name__ == "__main__":
    main()

