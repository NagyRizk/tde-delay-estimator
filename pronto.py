"""PRONTO, third-party processed copy: 0.25 s window means of pressure, steady flow per condition."""
import numpy as np, pandas as pd
from core import prewhiten, xcorr
from dtf import compression_factor
d = pd.read_csv("pr/data/processed_data.csv"); rng = np.random.default_rng(0); L = 20; rows = []
tags = [c for c in d if c.endswith("_Mean")]
for key, g in d.groupby(["Target_Label","Air_Flow_sm3h","Water_Flow_kgs"], sort=False):
    n = len(g)
    if n < 160: continue
    for j in tags[1:]:
        u, y = g[tags[0]].values, g[j].values
        a, b = prewhiten(u, y)
        # lags from -L to L: positive means P4 leads
        def scan(p, q):
            return np.r_[xcorr(q, p, L, n-L, L)[:0:-1], xcorr(p, q, L, n-L, L)]
        r = scan(a, b)
        sur = [scan(a, np.roll(b, rng.integers(40, n-40))).max() for _ in range(99)]
        k = int(r.argmax()) - L
        rows.append((*key, n, j[:-5], k*0.25, bool(r.max() > np.quantile(sur, .99))))
df = pd.DataFrame(rows, columns=["slugging","air","water","samples","to_tag","lag_s","significant"])
df.to_csv("results/pronto.csv", index=False)
s = df[df.significant]
print(len(df.groupby(["slugging","air","water"])), "conditions", len(df), "pairs", len(s), "significant")
print(s.groupby("slugging").lag_s.describe()); print(s.lag_s.value_counts().head(12))
print(s.pivot_table(index="to_tag", columns="slugging", values="lag_s", aggfunc=["median","count","std"]).round(2))
