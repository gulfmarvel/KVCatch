import os
import pandas as pd
import matplotlib.pyplot as plt

df = pd.read_csv("results/tables/summary.csv")
os.makedirs("paper/figs", exist_ok=True)
for m in df["model"].unique():
    d = df[df["model"] == m]
    plt.figure()
    for mode in d["mode"].unique():
        dd = d[d["mode"] == mode]
        plt.plot(dd["ctx"], dd["elapsed_s"], marker="o", label=mode)
    plt.title(f"Latency vs Context: {m}")
    plt.xlabel("Context length")
    plt.ylabel("Latency (s)")
    plt.legend()
    plt.savefig(f"paper/figs/latency_{m.split('/')[-1]}.png", dpi=150)

