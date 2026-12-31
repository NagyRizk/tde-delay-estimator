"""DaISy 97-002 heat exchanger: input = liquid flow q, output = outlet temperature th, Ts = 1 s."""
import numpy as np, pandas as pd
from core import prewhiten, xcorr
from dtf import analyze
src = open("bjorklund.py").read(); exec(src[:src.index("rows = []")])
d = np.loadtxt("ex/exchanger/exchanger.dat"); q, th = d[:,1], d[:,2]
rows = []
for name, flow in [("app, no flow", None), ("app, flow-corrected", q)]:
    o = analyze(q, th, flow)
    rows.append((name, "all", np.median(o["static"]), np.median(o["tracked"]), o["verdict"], "; ".join(o["reasons"])))
parts = [("all", slice(None))] + [("part %d" % (i+1), slice(i*1000,(i+1)*1000)) for i in range(4)]
for label, s in parts:
    u, y = q[s]-q[s].mean(), th[s]-th[s].mean()
    a, b = prewhiten(u, y); c = xcorr(a, b, 40, len(a), 40)
    signed = [np.corrcoef(a[40-k:len(a)-k], b[40:])[0,1] for k in range(41)]
    first = next(k for k in range(41) if abs(signed[k]) > 4/np.sqrt(len(a)))
    for m, est in [("correlation peak", c.argmax()), ("first clear response", first),
                   ("ARX scan", arxstruc(u, y)), ("OE scan", oe_scan(u, y))]:
        rows.append((m, label, est, np.nan, "", ""))
    if label == "all": print("signed correlation, lags 0-20:", np.round(signed[:21], 2).tolist())
df = pd.DataFrame(rows, columns=["method","data","delay_s","tracked_delay_s","verdict","reasons"])
df.to_csv("results/daisy.csv", index=False); print(df.to_string(index=False))
