import numpy as np, pandas as pd, time
from core import *
W, STEP = 250, 50

def warp(u, y, F, veff_max=80):
    V = np.cumsum(F); dv = 1.0
    g = np.arange(V[0], V[-1], dv); t = np.arange(len(F))
    tg = np.interp(g, V, t)
    uw, yw = prewhiten(np.interp(tg, t, u), np.interp(tg, t, y))
    k = xcorr(uw, yw, 100, len(g)).argmax()
    Vin = V - k*dv
    return t - np.interp(Vin, V, t), k*dv

def run(sc, seed):
    rng = np.random.default_rng(seed)
    base = {"V0 constant":"const","V1 step":"step","V2 ramp":"ramp","V3 random flow":"rand",
            "V4 noisy flow":"rand","S7 compressed":"rand","V5 uncoupled":"rand"}[sc]
    F = flow(base, N, rng); u = ar(N, rng, 0.9)
    x, D = transport(u, F, VEFF)
    if sc == "V5 uncoupled": x = ar(N, rng, 0.9)
    y = lag1(x, 4) + 0.05*rng.standard_normal(N)
    Fm = F.copy()
    if sc == "V4 noisy flow":
        Fm = F*(1 + 0.15*rng.standard_normal(N)) * 1.10   # noise + 10% bias
        Fm[2000:2300] = Fm[1999]                           # frozen sensor
    if sc == "S7 compressed":
        u = swinging_door(u, 0.25*u.std()); y = swinging_door(y, 0.25*y.std())
    up, yp = prewhiten(u, y)
    ends = np.arange(KMAX+W+20, N, STEP); mid = ends - W//2
    out = {}; t0 = time.time()
    k = xcorr(up, yp, 100, N).argmax(); out["static CCF"] = (np.full(len(ends), k), time.time()-t0)
    t0 = time.time(); Sc = np.array([xcorr(up, yp, e-W, e) for e in ends]); tc = time.time()-t0
    out["sliding CCF"] = (Sc.argmax(1), tc)
    out["CCF+Viterbi"] = (viterbi(Sc), tc)
    t0 = time.time(); Sd = np.array([dcor_lags(up, yp, e-W, e) for e in ends]); td = time.time()-t0
    out["sliding dCor"] = (Sd.argmax(1), td)
    out["dCor+Viterbi"] = (viterbi(Sd), td)
    t0 = time.time(); Dw, _ = warp(u, y, Fm); out["flow warping"] = (Dw[mid], time.time()-t0)
    return out, D[mid], Sc.max(1)

rows = []; null = []
for sc in ["V0 constant","V1 step","V2 ramp","V3 random flow","V4 noisy flow","S7 compressed"]:
    for seed in range(3):
        out, D, pk = run(sc, seed)
        for m,(est,t) in out.items():
            e = est - D
            rows.append((sc, m, np.sqrt(np.mean(e**2)), np.mean(np.abs(e) <= 3)*100, t))
    print(sc, flush=True)
df = pd.DataFrame(rows, columns=["scenario","method","rmse","within3","sec"])
g = df.groupby(["method","scenario"]).mean()
print(g.rmse.unstack().round(1).to_string()); print(g.within3.unstack().round(0).to_string())
print(df.groupby("method").sec.mean().round(3))
df.to_csv("results/phase2_results.csv", index=False)

# Null test: circular-shift surrogates on the global max correlation
fp_naive = fp_sur = 0; R = 100
for s in range(R):
    rng = np.random.default_rng(1000+s)
    a, b = ar(2000, rng, 0.97), ar(2000, rng, 0.97)
    obs = xcorr(a, b, KMAX, 2000).max()
    fp_naive += obs > 1.96/np.sqrt(1920)
    ap, bp = prewhiten(a, b); o = xcorr(ap, bp, KMAX, 2000).max()
    sur = [xcorr(ap, np.roll(bp, rng.integers(200, 1800)), KMAX, 2000).max() for _ in range(99)]
    fp_sur += o > np.quantile(sur, 0.95)
print("uncoupled false positives %: naive", fp_naive, "prewhiten+surrogate", fp_sur)
