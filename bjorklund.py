"""Bjorklund open-loop benchmark (LiTH-ISY-R-2513): 4 systems, 3 inputs, SNR 1 and 100, 500 samples.
True delay after sampling is 10. The random signals are our own construction of the RBS inputs."""
import numpy as np, pandas as pd
from scipy.signal import cont2discrete, lfilter, butter
from core import prewhiten, xcorr
P = np.polymul; S2 = np.sqrt(2)
SYS = {"slow2": ([1], P([10,1],[1,1])), "fast2": ([1], P([1,1],[.1,1])),
       "real4": (.05*P([1,.9],[1,.4]), P(P([1,1],[1,.6]), P([1,.3],[1,.1]))),
       "cplx4": (P([1,.9],[1,.4])/36, P([1,.1*S2,.01],[1,S2,1]))}
def inp(kind, rng):
    if kind == "steps": return np.r_[np.zeros(50), np.ones(150), -np.ones(150), np.zeros(150)]
    if kind == "rbs_full": return np.where(rng.random(500) < .5, -1.0, 1.0)
    b, a = butter(8, [.1,.3], "bandpass")
    return np.where(lfilter(b, a, rng.standard_normal(700))[200:] >= 0, 1.0, -1.0)

def lagged(v, lags): return np.column_stack([np.r_[np.zeros(k), v[:len(v)-k]] for k in lags])

def arxstruc(u, y, na=10, nb=5):
    loss = []
    for nk in range(1, 21):
        X = np.column_stack([-lagged(y, range(1,na+1)), lagged(u, range(nk,nk+nb))])[30:]
        loss.append(np.sum((y[30:] - X@np.linalg.lstsq(X, y[30:], rcond=None)[0])**2))
    return 1 + int(np.argmin(loss))

def oe_scan(u, y, iters=8):
    """Output-error delay scan (2 poles, 1 gain) using Steiglitz-McBride iterations."""
    loss = []
    for nk in range(1, 21):
        ud = lagged(u, [nk])[:,0]; a = np.array([1.0, 0, 0]); best = np.inf
        for _ in range(iters):
            yf, uf = lfilter([1], a, y), lfilter([1], a, ud)
            X = np.column_stack([-lagged(yf, [1,2]), uf])[30:]
            th = np.linalg.lstsq(X, yf[30:], rcond=None)[0]
            r = np.roots(np.r_[1, th[:2]])                      # keep the filter stable
            r = np.where(np.abs(r) > .98, .98*r/np.abs(r), r); a = np.real(np.poly(r))
            best = min(best, np.sum((y - lfilter([th[2]], a, ud))[30:]**2))
        loss.append(best)
    return 1 + int(np.argmin(loss))

def ccf(u, y):
    a, b = prewhiten(u - u.mean(), y - y.mean())
    return int(xcorr(a, b, 40, 500, 30).argmax())

rows = []
for s, (num, den) in SYS.items():
    bz, az, _ = cont2discrete((num, den), 1.0, "zoh"); bz = bz.ravel()
    for kind in ["rbs_band","rbs_full","steps"]:
        for snr in [1, 100]:
            rng = np.random.default_rng(1)
            u = inp(kind, rng); clean = lfilter(bz, az, np.r_[np.zeros(9), u[:-9]])
            for trial in range(50):
                y = clean + rng.standard_normal(500)/np.sqrt(snr)
                for m, f in [("CCF (app method)", ccf), ("ARX scan", arxstruc), ("OE scan", oe_scan)]:
                    rows.append((s, kind, snr, m, f(u, y) - 10))
    print(s, flush=True)
df = pd.DataFrame(rows, columns=["system","input","snr","method","error"]); df.to_csv("results/bjorklund.csv", index=False)
r = df.groupby(["method","system","input","snr"]).error.apply(lambda e: np.sqrt(np.mean(e**2))).reset_index()
for by in ["system","input","snr"]: print(r.pivot_table(index="method", columns=by, values="error").round(1))
print(r.groupby("method").error.mean().round(2))
