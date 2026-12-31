"""Checks on known cases. usage: python tests.py"""
import glob, numpy as np, pandas as pd
from dtf import analyze
from tank import simulate
from steptest import step_delay, physics_check
# 1 real single-phase pipe
water = np.pi/4*0.05248**2*39*992; wall = 1 + np.pi/4*(0.0603**2-0.05248**2)*39*7800*480/(water*4180)
for f in sorted(glob.glob("data_ulg/*.mos")):
    d = pd.read_csv(f, skiprows=2, header=None).values
    t = np.arange(d[0,0], d[-1,0]); m, out, inn = (np.interp(t, d[:,0], d[:,c]) for c in (1,3,5))
    k = step_delay(inn, out)
    print(f[-14:-4], "declined" if k is None else "%d s, %s (%.0f s)" % (k, *physics_check(k, water, np.median(m), wall)))
# 2 simulated cases: verdict and tracked error in samples
for case in ["constant flow", "flow drop", "closed loop, flat", "independent noise", "compressed"]:
    u, y, F, r, D = simulate(case, 20)
    o = analyze(u, y, F, r if case.startswith("closed") else None)
    print(case, "|", o["verdict"], "| rmse %.1f" % np.sqrt(np.mean((o["tracked"]-D)[200:-200]**2)))
