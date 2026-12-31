"""Fortuna SRU and debutanizer (public mirror, normalised data, no true delays)."""
import numpy as np, pandas as pd
from core import prewhiten, xcorr
rng = np.random.default_rng(0); rows = []
sets = [("SRU","data/SRU/SRU_data.csv",["H2S","SO2"],1,40), ("debutanizer","data/DC/debutanizer_column.csv",["y_1"],6,20)]
for name, path, outs, ts, L in sets:
    d = pd.read_csv("soft/"+path, encoding="utf-8-sig")
    for o in outs:
        for c in [c for c in d if c.startswith("x_")]:
            res = []
            for part in (d, d.iloc[:len(d)//2], d.iloc[len(d)//2:]):
                a, b = prewhiten(part[c].values, part[o].values); n = len(a)
                r = xcorr(a, b, L, n-L, L)
                sur = [xcorr(a, np.roll(b, rng.integers(100, n-100)), L, n-L, L).max() for _ in range(99)]
                res.append((int(r.argmax())*ts, r.max() > np.quantile(sur, .99)))
            (all_, s), (h1, s1), (h2, s2) = res
            stable = s and s1 and s2 and max(all_,h1,h2)-min(all_,h1,h2) <= 2*ts
            rows.append((name, c, o, all_, s, h1, h2, stable))
df = pd.DataFrame(rows, columns=["set","input","output","lag_min","significant","first_half","second_half","stable"])
df.to_csv("results/refinery.csv", index=False); print(df.to_string(index=False))
