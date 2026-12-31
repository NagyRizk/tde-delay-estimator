"""PRONTO 0912 cut at operation-log flow changes. usage: python pronto_flow.py <unzipped folder>"""
import sys, numpy as np, pandas as pd
from scipy.stats import spearmanr
from dtf import analyze
from pronto_load import days
from pronto_raw_pairs import PAIRS
# minutes after 10:00. From the operation log; 141 (air 100->50) read from the flowmeters.
CHANGES = [2,35,43,50,58,68,79,93,111,133,141,150,158,169,178,186,198,207,215]
SETTLE = 90   # seconds dropped after each change (a choice, not measured)
d = next(d for n, d, _ in days(sys.argv[1]) if n.startswith("0912"))
x = lambda c: pd.to_numeric(d[c], errors="coerce").interpolate().bfill().values
air = x("FT305/OUT.CV") + x("FT302/OUT.CV")                 # Sm3/h
water = x("FT102/OUT.CV") + x("FT104/OUT.CV")               # kg/s
P = x("PT417/OUT.CV") + 1.013                                # report: barg, so add atmosphere
Q = np.clip(air*1.013/P/3600 + water/1000, 1e-4, None)      # mixture m3/s, temperature ignored
rows = []
for a, b in zip(CHANGES, CHANGES[1:]):
    s = slice(a*60+SETTLE, b*60)
    for name, i, o in PAIRS:
        if s.stop - s.start < 320: continue
        r = analyze(x(i)[s], x(o)[s], Q[s], kmax=60, window=60)
        rows.append((a, b, np.median(air[s]), np.median(water[s]), np.median(Q[s]), name, r["verdict"], r["lag"],
                     *r["methods"]["ARX"], *r["methods"]["CCF"]))
seg = pd.DataFrame(rows, columns="from_min to_min air water Q pair verdict lag_s arx_lag arx_p ccf_lag ccf_p".split())
seg.to_csv("results/pronto_segments.csv", index=False)
print(pd.crosstab(seg.pair, seg.verdict).to_string())
for name, g in seg.groupby("pair"):
    for label, h, col in [("verdict not Unclear", g[g.verdict != "Unclear"], "lag_s"),
                          ("ARX p<=0.05, lag 1-53", g[(g.arx_p <= .05) & g.arx_lag.between(1, 53)], "arx_lag")]:
        if len(h) >= 5:
            rho, p = spearmanr(h.Q, h[col]); print(f"{name} [{label}] n={len(h)} rho={rho:.2f} p={p:.2f}")
        else: print(f"{name} [{label}] n={len(h)}: too few to test")
print(seg[seg.verdict != "Unclear"][["from_min","air","water","pair","verdict","lag_s"]].round(2).to_string(index=False))
# whole run: does warping by Q help?
s = slice(35*60, 215*60)
for name, i, o in PAIRS:
    for label, f in [("no flow", None), ("warped", Q[s])]:
        r = analyze(x(i)[s], x(o)[s], f, kmax=60)
        print(f"{name} | {label} | {r['verdict']} | lag {r['lag']} | ARX {r['methods']['ARX']} CCF {r['methods']['CCF']} dCor {r['methods']['dCor']}")
