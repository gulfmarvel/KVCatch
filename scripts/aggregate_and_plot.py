#!/usr/bin/env python
import argparse, glob, json, os, statistics
import pandas as pd
import matplotlib.pyplot as plt


def load_jsonl(path):
    rows=[]
    with open(path) as f:
        for ln in f:
            ln=ln.strip()
            if not ln: continue
            try:
                rows.append(json.loads(ln))
            except Exception:
                pass
    return rows


def pareto_from_files(pattern, ratio_key='stream_ratio'):
    records=[]
    for fn in sorted(glob.glob(pattern)):
        base=os.path.basename(fn)
        try:
            r=float(base.split('_')[-2])  # ..._streamr_{r}_n10.jsonl
        except Exception:
            try:
                r=float(base.split('_')[-1].split('.jsonl')[0])
            except Exception:
                continue
        rows=load_jsonl(fn)
        lat=[x.get('elapsed_s') for x in rows if 'elapsed_s' in x]
        tok=[x.get('tok_s') for x in rows if 'tok_s' in x]
        bpt=[x.get('bytes_per_tok') for x in rows if 'bytes_per_tok' in x]
        if not lat: continue
        rec={
            ratio_key: r,
            'n': len(lat),
            'p50_lat': statistics.median(lat),
            'p99_lat': sorted(lat)[-1],
            'p50_tok_s': statistics.median(tok) if tok else None,
            'bytes_per_tok': bpt[0] if bpt else None,
            'file': fn,
        }
        records.append(rec)
    return pd.DataFrame(records).sort_values(ratio_key)


def batch_from_summary(summary_path):
    # file contains multiple lines; final JSON object has "runs"
    import re
    text=open(summary_path).read()
    match=re.findall(r"\{\s*\n\s*\"runs\": \[.*?\]\s*\n\}\s*\n?", text, flags=re.S)
    if not match:
        return pd.DataFrame()
    data=json.loads(match[-1])
    return pd.DataFrame(data['runs'])


def latency_context_csv(hf64, hf131, v64, v131, out_csv, out_png):
    def summarize(fn):
        rows=load_jsonl(fn)
        lat=[(x['elapsed_s'] if 'elapsed_s' in x else x.get('latency_s')) for x in rows if ('elapsed_s' in x or 'latency_s' in x)]
        return {'p50': statistics.median(lat), 'p99': sorted(lat)[-1]}
    hf64s=summarize(hf64)
    hf131s=summarize(hf131)
    v64s=summarize(v64)
    v131s=summarize(v131)
    df=pd.DataFrame([
        {'stack':'HF','ctx':65536, 'p50':hf64s['p50'],'p99':hf64s['p99']},
        {'stack':'HF','ctx':131000,'p50':hf131s['p50'],'p99':hf131s['p99']},
        {'stack':'vLLM','ctx':65536,'p50':v64s['p50'],'p99':v64s['p99']},
        {'stack':'vLLM','ctx':131000,'p50':v131s['p50'],'p99':v131s['p99']},
    ])
    os.makedirs('results/tables', exist_ok=True)
    df.to_csv(out_csv, index=False)
    # plot
    plt.figure(figsize=(5,4))
    for stack, g in df.groupby('stack'):
        plt.plot(g['ctx'], g['p50'], marker='o', label=f'{stack} p50')
        plt.plot(g['ctx'], g['p99'], marker='x', linestyle='--', label=f'{stack} p99')
    plt.xlabel('Context tokens')
    plt.ylabel('Latency (s)')
    plt.title('Latency vs Context')
    plt.legend()
    os.makedirs('paper/figs', exist_ok=True)
    plt.tight_layout(); plt.savefig(out_png)


def main():
    os.makedirs('results/tables', exist_ok=True)
    # Pareto Qwen
    dfq=pareto_from_files('results/runs/hf_qwen64k_streamr_*_n10.jsonl','stream_ratio')
    dfq.to_csv('results/tables/pareto_qwen64k.csv', index=False)
    plt.figure(figsize=(5,4))
    plt.plot(dfq['bytes_per_tok'], dfq['p50_lat'], marker='o')
    plt.xlabel('Bytes per token'); plt.ylabel('p50 latency (s)'); plt.title('Qwen 64k Pareto')
    os.makedirs('paper/figs', exist_ok=True)
    plt.tight_layout(); plt.savefig('paper/figs/pareto_qwen64k.png')
    # Pareto LLaMA
    dfl=pareto_from_files('results/runs/hf_llama64k_streamr_*_n10.jsonl','stream_ratio')
    dfl.to_csv('results/tables/pareto_llama64k.csv', index=False)
    plt.figure(figsize=(5,4))
    plt.plot(dfl['bytes_per_tok'], dfl['p50_lat'], marker='o')
    plt.xlabel('Bytes per token'); plt.ylabel('p50 latency (s)'); plt.title('LLaMA 64k Pareto')
    plt.tight_layout(); plt.savefig('paper/figs/pareto_llama64k.png')
    # Batch scaling tables (64k/131k)
    b64=batch_from_summary('results/runs/hf_batch_base64k_summary.json')
    s64=batch_from_summary('results/runs/hf_batch_stream64k_summary.json')
    b64['mode']='base'; s64['mode']='stream'
    bdf=pd.concat([b64,s64], ignore_index=True)
    bdf.to_csv('results/tables/batch_hf_64k.csv', index=False)
    b131=batch_from_summary('results/runs/hf_batch_base131k_summary.json')
    s131=batch_from_summary('results/runs/hf_batch_stream131k_summary.json')
    if not b131.empty and not s131.empty:
        b131['mode']='base'; s131['mode']='stream'
        pd.concat([b131,s131], ignore_index=True).to_csv('results/tables/batch_hf_131k.csv', index=False)
    # Latency vs context plot (HF & vLLM)
    latency_context_csv(
        hf64='results/runs/hf_qwen64k_streamr_0.0_n10.jsonl',
        hf131='results/runs/hf_qwen_131k_modelres.jsonl',
        v64='results/runs/vllm_qwen_64k.jsonl',
        v131='results/runs/vllm_qwen_131k.jsonl',
        out_csv='results/tables/latency_vs_ctx.csv',
        out_png='paper/figs/latency_vs_ctx.png'
    )
    # vLLM concurrency curves
    for label in ['64k','131k']:
        path=f'results/runs/vllm_batch_{label}.jsonl'
        rows=load_jsonl(path)
        if not rows: continue
        df=pd.DataFrame(rows)
        df.to_csv(f'results/tables/vllm_batch_{label}.csv', index=False)
        plt.figure(figsize=(5,4))
        plt.plot(df['N'], df['p50_s'], marker='o', label='p50'); plt.plot(df['N'], df['p99_s'], marker='x', linestyle='--', label='p99')
        plt.xlabel('Concurrency N'); plt.ylabel('Latency (s)'); plt.title(f'vLLM batch {label}')
        plt.legend(); plt.tight_layout(); plt.savefig(f'paper/figs/vllm_batch_{label}.png')
    print('Wrote CSVs to results/tables and figs to paper/figs')


if __name__ == '__main__':
    main()
