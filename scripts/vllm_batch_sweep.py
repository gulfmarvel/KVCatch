#!/usr/bin/env python3
import argparse
import json
import time
import math
import threading
from concurrent.futures import ThreadPoolExecutor, as_completed
import requests


def percentile(values, q):
    if not values:
        return None
    s = sorted(values)
    if len(s) == 1:
        return s[0]
    k = (len(s)-1) * (q / 100.0)
    f = math.floor(k)
    c = math.ceil(k)
    if f == c:
        return s[int(k)]
    d0 = s[f] * (c - k)
    d1 = s[c] * (k - f)
    return d0 + d1


def make_prompt(ctx_tokens, new_tokens, word="lorem"):
    ctx_eff = max(1, ctx_tokens - (new_tokens + 1))
    return " ".join([word] * ctx_eff)


def get_server_models(base_url, timeout=10):
    try:
        r = requests.get(f"{base_url}/models", timeout=timeout)
        return r.status_code, r.text
    except Exception as e:
        return None, str(e)


def scrape_metrics(base_url_root, timeout=3):
    try:
        r = requests.get(f"{base_url_root}/metrics", timeout=timeout)
        if r.status_code != 200:
            return {}
        lines = r.text.splitlines()
        interesting = {}
        for ln in lines:
            if ln.startswith("#"):
                continue
            if "gpu" in ln.lower() and ("mem" in ln.lower() or "memory" in ln.lower()):
                try:
                    parts = ln.split()
                    if len(parts) >= 2:
                        name = parts[0]
                        val = float(parts[-1])
                        interesting[name] = val
                except Exception:
                    pass
        return interesting
    except Exception:
        return {}


def do_completion(base_url, model, prompt, new_tokens, temperature=0.0, top_p=1.0, timeout=120):
    url = f"{base_url}/completions"
    headers = {"Content-Type": "application/json"}
    payload = {
        "model": model,
        "prompt": prompt,
        "max_tokens": int(new_tokens),
        "temperature": float(temperature),
        "top_p": float(top_p),
    }
    t0 = time.time()
    try:
        resp = requests.post(url, headers=headers, json=payload, timeout=timeout)
        dt = time.time() - t0
        if resp.status_code == 200:
            data = resp.json()
            text = ""
            try:
                text = data["choices"][0]["text"]
            except Exception:
                text = str(data)[:200]
            return True, dt, text, ""
        else:
            return False, time.time() - t0, "", f"http {resp.status_code}: {resp.text[:200]}"
    except Exception as e:
        return False, time.time() - t0, "", str(e)


def run_batch(base_url, model, ctx, new, N, word="lorem", temperature=0.0, top_p=1.0):
    prompt = make_prompt(ctx, new, word=word)
    latencies = []
    errors = []
    lock = threading.Lock()

    def _one():
        ok, dt, _, err = do_completion(base_url, model, prompt, new, temperature, top_p)
        with lock:
            if ok:
                latencies.append(dt)
            else:
                errors.append(err)

    t0 = time.time()
    with ThreadPoolExecutor(max_workers=N) as ex:
        futs = [ex.submit(_one) for _ in range(N)]
        for f in as_completed(futs):
            _ = f.result()
    wall = time.time() - t0

    oks = len(latencies)
    return {
        "N": N,
        "ok": oks,
        "total": N,
        "wall_s": wall,
        "p50_s": percentile(latencies, 50.0),
        "p99_s": percentile(latencies, 99.0),
        "errors": errors[:3]
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base-url", required=True)
    ap.add_argument("--model", required=True)
    ap.add_argument("--ctx", type=int, default=65536)
    ap.add_argument("--new", type=int, default=64)
    ap.add_argument("--concurrency", default="1,2,4,8")
    ap.add_argument("--prompt-word", default="lorem")
    ap.add_argument("--temperature", type=float, default=0.0)
    ap.add_argument("--top_p", type=float, default=1.0)
    ap.add_argument("--scrape-metrics", action="store_true")
    ap.add_argument("--metrics-url-root", default=None)
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    base = args.base_url.rstrip("/")
    metrics_root = args.metrics_url_root or base.replace("/v1", "")

    status, body = get_server_models(base)
    if status != 200:
        print(json.dumps({"error": "models endpoint not healthy", "status": status, "body": body}, indent=2))
        return

    m0 = scrape_metrics(metrics_root) if args.scrape_metrics else {}

    results = {"base_url": base, "model": args.model, "ctx": args.ctx, "new": args.new,
               "temperature": args.temperature, "top_p": args.top_p, "runs": []}
    conc_list = [int(x) for x in args.concurrency.split(",")]
    for N in conc_list:
        rec = run_batch(base, args.model, args.ctx, args.new, N,
                        word=args.prompt_word, temperature=args.temperature, top_p=args.top_p)
        print(json.dumps(rec, indent=2))
        results["runs"].append(rec)
        if args.out:
            with open(args.out, "a") as f:
                f.write(json.dumps(rec) + "\n")

    if args.scrape_metrics:
        m1 = scrape_metrics(metrics_root)
        results["metrics_before"] = m0
        results["metrics_after"] = m1

    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()

