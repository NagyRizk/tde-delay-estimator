"""Raw PRONTO 1 Hz DeltaV exports, in 30-minute blocks. usage: python pronto_raw.py <unzipped folder> [day-file substrings]"""
import sys, glob, hashlib, numpy as np, pandas as pd
from dtf import analyze
from pronto_raw_pairs import PAIRS
seen, rows = set(), []
for f in sorted(glob.glob(sys.argv[1] + "/C*/*/Process Data/*.csv")):
    h = hashlib.md5(open(f, "rb").read()).hexdigest()
    if h in seen: continue          # test folders repeat the same day file
    seen.add(h)
    if sys.argv[2:] and not any(a in f for a in sys.argv[2:]): continue
    lines = open(f, errors="replace").read().splitlines()
    top = next(k for k, l in enumerate(lines[:10]) if "FT305/OUT.CV" in l)   # tag-name row
    d = pd.read_csv(f, skiprows=top, low_memory=False, encoding_errors="replace").iloc[1:]
    for name, i, o in PAIRS:
        if i not in d or o not in d: continue
        x = d[[i, o]].apply(pd.to_numeric, errors="coerce").dropna().values
        for b in range(len(x)//1800):
            u, y = x[b*1800:(b+1)*1800].T
            try: r = analyze(u, y, kmax=60)
            except ValueError: continue
            rows.append((f.split("/")[-1][:-4], b, name, r["verdict"], r["lag"], r["compression"],
                         *[v for m in ("ARX", "CCF", "dCor") for v in r["methods"][m]], "; ".join(r["reasons"])))
    print(f.split("/")[-1], flush=True)
df = pd.DataFrame(rows, columns=["day","block","pair","verdict","lag_s","compression","arx_lag","arx_p",
                                 "ccf_lag","ccf_p","dcor_lag","dcor_p","reasons"])
df.to_csv("results/pronto_raw_%s.csv" % "_".join(sys.argv[2:] or ["all"]), index=False)
print(pd.crosstab(df.pair, df.verdict))
print(df[df.verdict != "Unclear"][["day","block","pair","verdict","lag_s","compression"]].to_string(index=False))
print("compression>3:", (df.compression > 3).sum(), "of", len(df))
