"""50 unseen seeds, tool vs plain cross-correlation. Resumable: rerun until it prints a summary."""
import os, time, numpy as np, pandas as pd
from dtf import analyze
from tank import simulate
CASES = ["constant flow","flow drop","ramp and sine","drifting volume","closed loop + setpoint",
         "closed loop, flat","independent noise","compressed"]
OUT, t0 = "results/montecarlo.csv", time.time()
done = set()
if os.path.exists(OUT): done = set(map(tuple, pd.read_csv(OUT)[["case","seed"]].values))
for seed in range(100, 150):
    for case in CASES:
        if (case, seed) in done: continue
        if time.time()-t0 > 270: raise SystemExit("rerun: %d of 400 done" % len(done))
        u, y, F, r, D = simulate(case, seed)
        o = analyze(u, y, F, r if case.startswith("closed") else None)
        a, b, n = u-u.mean(), y-y.mean(), len(u)        # plain cross-correlation
        cc = [np.corrcoef(a[:n-k], b[k:])[0,1] for k in range(81)]
        k = int(np.nanargmax(np.abs(cc)))
        err = lambda est: float(np.sqrt(np.mean(((est-D)[200:-200])**2)))
        pd.DataFrame([dict(case=case, seed=seed, verdict=o["verdict"], tool_rmse=err(o["tracked"]),
              ccf_rmse=err(k), ccf_reports=bool(abs(cc[k]) > 1.96/np.sqrt(n)))]).to_csv(
              OUT, mode="a", header=not os.path.exists(OUT), index=False)
        done.add((case, seed))
d = pd.read_csv(OUT); d["tool_reports"] = d.verdict != "Unclear"
g = d.groupby("case")
s = pd.DataFrame({"runs": g.size(), "ccf_err": g.ccf_rmse.median(), "tool_err": g.tool_rmse.median(),
    "tool_err_p90": g.tool_rmse.quantile(.9), "ccf_reports_%": 100*g.ccf_reports.mean(),
    "tool_reports_%": 100*g.tool_reports.mean()})
print(s.round(1).to_string()); print(pd.crosstab(d.case, d.verdict).to_string())
rep = d[d.tool_reports]; print("error where tool reports:", rep.groupby("case").tool_rmse.median().round(1).to_dict())
