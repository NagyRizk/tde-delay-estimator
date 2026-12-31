import numpy as np
from core import *
src = open("phase2.py").read(); exec(src[:src.index("def run")])
res = {}
for seed in range(3):
    rng = np.random.default_rng(seed)
    F = flow("rand", N, rng); u = ar(N, rng); V = np.cumsum(F)
    veff = np.linspace(22, 45, N)              # holdup drifts, unmeasured
    tin = np.interp(V - veff, V, np.arange(N))
    D = np.where(V - veff >= V[0], np.arange(N)-tin, veff/F[0])
    y = lag1(np.interp(np.arange(N)-D, np.arange(N), u), 4) + 0.05*rng.standard_normal(N)
    up, yp = prewhiten(u, y)
    ends = np.arange(KMAX+W+20, N, STEP); mid = ends-W//2
    Sc = np.array([xcorr(up, yp, e-W, e) for e in ends])
    Dw, _ = warp(u, y, F)
    # hybrid: track the residual volume lag on warped signals
    g = np.arange(V[0], V[-1], 1.0); tg = np.interp(g, V, np.arange(N))
    uw, yw = prewhiten(np.interp(tg, np.arange(N), u), np.interp(tg, np.arange(N), y))
    ve = np.arange(KMAX+W+20, len(g), STEP)
    path = viterbi(np.array([xcorr(uw, yw, e-W, e) for e in ve]))
    kv = np.interp(V, g[ve-W//2], path)
    Dh = (np.arange(N) - np.interp(V-kv, V, np.arange(N)))[mid]
    for m, est in [("CCF+Viterbi", viterbi(Sc)), ("flow warping", Dw[mid]), ("warp+Viterbi", Dh)]:
        e = est - D[mid]; res.setdefault(m, []).append((np.sqrt(np.mean(e**2)), np.mean(np.abs(e)<=3)*100))
for m, v in res.items(): print(m, "rmse %.1f within3 %.0f%%" % tuple(np.mean(v, 0)))
