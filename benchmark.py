import numpy as np, pandas as pd
from dtf import analyze
from tank import simulate
CASES = ["constant flow","flow drop","ramp and sine","drifting volume","closed loop + setpoint",
         "closed loop, flat","independent noise","compressed"]
rows = []
for case in CASES:
    for seed in range(10, int(__import__("os").environ.get("END", 15))):   # seeds not used while tuning
        u, y, F, r, D = simulate(case, seed)
        sp = r if case.startswith("closed") else None
        out = analyze(u, y, F, sp)
        noflow = analyze(u, y, None, sp)
        for name, est in [("static, no flow", noflow["static"]), ("tracked, no flow", noflow["tracked"]),
                          ("flow warping", out["static"]), ("warping + tracking", out["tracked"])]:
            e = (est - D)[200:-200]
            rows.append((case, seed, name, np.sqrt(np.mean(e**2)), out["verdict"], out["compression"]))
    print(case, flush=True)
df = pd.DataFrame(rows, columns=["case","seed","method","rmse","verdict","compression"])
df.to_csv("results/heated_tank.csv", index=False)
print(df.pivot_table(index="case", columns="method", values="rmse").round(1).to_string())
v = df[df.method=="warping + tracking"]
print(pd.crosstab(v.case, v.verdict)); print(v.groupby("case").compression.mean().round(1))
