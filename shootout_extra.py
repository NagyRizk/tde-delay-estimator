"""Closed loop on the full record, and PCMCI+. usage: python shootout_extra.py"""
import time, numpy as np, pandas as pd
from tigramite import data_processing as pp
from tigramite.pcmci import PCMCI
from tigramite.independence_tests.parcorr import ParCorr
from shootout import *
from dtf import _project
def pcmci(u, y):
    p = PCMCI(pp.DataFrame(np.column_stack([u, y])), cond_ind_test=ParCorr(), verbosity=0)
    link = {0: {(0, -1): "-->"}, 1: {**{(0, -k): "-?>" for k in range(1, 61)}, (1, -1): "-->"}}
    res = p.run_pcmciplus(tau_min=1, tau_max=60, pc_alpha=.01, link_assumptions=link)
    pv, val = res["p_matrix"][0, 1, 1:], np.abs(res["val_matrix"][0, 1, 1:])
    ok = pv < .05/60
    return (int(np.argmax(np.where(ok, val, 0)))+1) if ok.any() else None
rows, t0 = [], time.time()
for case, seeds in [(c, range(200, 205)) for c in ACC] + [("independent noise", range(200, 220))]:
    for seed in seeds:
        if time.time()-t0 > 230: break
        u, y, D = data(case, seed); k = pcmci(z(u), z(y))
        rows.append((case, k is not None, np.nan if D is None or k is None else D(k) if callable(D) else abs(k-D)))
d = pd.DataFrame(rows, columns=["case", "reports", "err"])
print(d.groupby("case").agg(runs=("reports", "size"), reports=("reports", "sum"), err=("err", "median")))
