"""Real single-phase check: ULg 39 m pipe (data from github.com/ibpsa/modelica-ibpsa). usage: python ulg.py"""
import glob, numpy as np, pandas as pd
from dtf import analyze
water = np.pi/4*0.05248**2*39*992                      # kg of water held
steel = np.pi/4*(0.0603**2-0.05248**2)*39*7800         # kg of pipe wall
wall = 1 + steel*480/(water*4180)                      # thermal slowing factor, insulation ignored
rows = []
for f in sorted(glob.glob("data_ulg/*.mos")):
    d = pd.read_csv(f, skiprows=2, header=None).values
    t = np.arange(d[0, 0], d[-1, 0], 1.0)
    m, out, inn = (np.interp(t, d[:, 0], d[:, c]) for c in (1, 3, 5))
    flow = np.median(m); fluid = water/flow
    def half(v):   # first time the signal reaches half of its largest rise, held 5 s
        base = np.median(v[:3]); z = (v-base)/(v.max()-base)
        return int(np.argmax(np.convolve(z > 0.5, np.ones(5), "valid") == 5))
    step = half(out) - half(inn)
    kmax = int(min(2.5*fluid*wall, len(t)-501))
    try:
        r = analyze(inn, out, m, kmax=kmax, window=250) if np.all(m > 0) else None
        verdict, lag = r["verdict"], float(np.median(r["static"]))
    except (ValueError, TypeError) as e:
        verdict, lag = "not run: "+str(e)[:40], np.nan
    rows.append((f[-18:-4].replace("DataULg",""), flow, fluid, fluid*wall, step, lag, verdict))
df = pd.DataFrame(rows, columns="test flow_kgs water_travel_s with_wall_s step_half_s tool_lag_s tool_verdict".split())
df.to_csv("results/ulg.csv", index=False)
print(round(wall, 3)); print(df.round(2).to_string(index=False))
