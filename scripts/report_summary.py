import pandas as pd
import numpy as np

df = pd.read_csv("results/tables/summary.csv")
df["tokens_per_s"] = 8 / df["elapsed_s"].replace(0, np.nan)
agg = df.groupby(["model","arch","ctx","mode"]).agg(
    p50_latency_s=("elapsed_s", lambda x: np.percentile(x, 50)),
    p99_latency_s=("elapsed_s", lambda x: np.percentile(x, 99)),
    p50_tok_s=("tokens_per_s", lambda x: np.percentile(x.dropna(), 50)),
    p99_tok_s=("tokens_per_s", lambda x: np.percentile(x.dropna(), 99)),
    runs=("elapsed_s","count")
).reset_index()
print(agg.to_string(index=False))
