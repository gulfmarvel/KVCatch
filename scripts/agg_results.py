import json, os, sys
import pandas as pd

rows = []
inp = sys.argv[1]
os.makedirs("results/tables", exist_ok=True)
with open(inp) as fh:
    for ln in fh:
        rows.append(json.loads(ln))
pd.DataFrame(rows).to_csv("results/tables/summary.csv", index=False)
print("Wrote results/tables/summary.csv")

