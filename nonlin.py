import numpy as np, pandas as pd, sys
from core import *
src = open("phase2.py").read(); exec(src[:src.index("def run")])
STEP = 100
F_ = {"linear": lambda x: x, "saturating": lambda x: np.tanh(2.5*x),
      "quadratic": lambda x: x*x, "ratio": lambda x: (x+2)**2/(1+np.abs(x+2)**3/10)}

def static(u, y, fn, rng):
    t = rng.choice(np.arange(KMAX, len(y)), 1200, replace=False)
    B = centred(y[t]); vb = (B*B).sum(); out = []
    for k in range(KMAX+1):
        A = centred(u[t-k]); out.append((A*B).sum()/np.sqrt((A*A).sum()*vb))
    return int(np.argmax(out))

rows = []
for name, f in F_.items():
    for drift in (False, True):
        for seed in range(3):
            rng = np.random.default_rng(seed); F = flow("rand", N, rng); u = ar(N, rng); V = np.cumsum(F)
            veff = np.linspace(22,45,N) if drift else np.full(N, VEFF)
            D = np.where(V-veff >= V[0], np.arange(N)-np.interp(V-veff, V, np.arange(N)), veff/F[0])
            z = f(np.interp(np.arange(N)-D, np.arange(N), u)); z = (z-z.mean())/z.std()
            y = lag1(z, 4) + 0.05*rng.standard_normal(N)
            ends = np.arange(KMAX+W+20, N, STEP); mid = ends-W//2
            g = np.arange(V[0], V[-1], 1.0); tg = np.interp(g, V, np.arange(N))
            uv, yv = np.interp(tg, np.arange(N), u), np.interp(tg, np.arange(N), y)
            ve = np.arange(KMAX+W+20, len(g), STEP)
            def back(kv): return (np.arange(N) - np.interp(V-kv, V, np.arange(N)))[mid]
            est = {"static dCor": np.full(len(mid), static(u, y, f, rng))}
            up, yp = prewhiten(u, y)
            est["track CCF"] = viterbi(np.array([xcorr(up,yp,e-W,e) for e in ends]))
            est["track dCor"] = viterbi(np.array([dcor_lags(u,y,e-W,e) for e in ends]))
            uvp, yvp = prewhiten(uv, yv)
            Sc = np.array([xcorr(uvp,yvp,e-W,e) for e in ve]); Sd = np.array([dcor_lags(uv,yv,e-W,e) for e in ve])
            for m, S in [("CCF", Sc), ("dCor", Sd)]:
                est["warp "+m] = back(np.full(N, S.mean(0).argmax()))
                est["warp+track "+m] = back(np.interp(V, g[ve-W//2], viterbi(S)))
            for m, v in est.items():
                e = v - D[mid]; rows.append((name, "drift" if drift else "fixed", m, np.sqrt(np.mean(e**2))))
        print(name, drift, flush=True)
    pd.DataFrame(rows, columns=["f","holdup","method","rmse"]).to_csv("results/nonlinear_results.csv", index=False)
df = pd.DataFrame(rows, columns=["f","holdup","method","rmse"])
for h, g_ in df.groupby("holdup"):
    print(h); print(g_.groupby(["method","f"]).rmse.mean().unstack().round(1).to_string())
