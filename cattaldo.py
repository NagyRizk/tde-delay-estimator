# Python port of CTTMRC/VTDE generate_synthetic_data.m (same structure, not same random numbers; no outliers)
import numpy as np, pandas as pd
from scipy.signal import lfilter
from core import centred, xcorr
AR = {"H1":[[.9],[.9],[.1]], "L1":[[.4],[.4],[.1]],
      "H2":[[.75,.2],[.75,.2],[.15,.1]], "L2":[[.55,.2],[.55,.2],[.15,.1]]}
def nz(v): return (v-np.median(v))/np.subtract(*np.percentile(v,[75,25]))
def gen(n, ar, rng):
    pad = 500
    X = [nz(lfilter([1], np.r_[1,-np.array(a)], rng.standard_normal(n+2*pad))[pad:]) for a in AR[ar]]
    c = np.array([.2028,-.8473,.4909]); c /= np.linalg.norm(c)
    x = np.zeros((len(X[0]), 9))
    for v in range(3):
        for copy in range(3):
            x[:,copy*3+v] = X[v]*np.roll(c,v)[copy] + np.sqrt(.05)*rng.standard_normal(len(X[0]))
    lags = [45,40,35,30,25,20,15,10,5]
    for i,L in enumerate(lags): x[:,i] = np.roll(x[:,i], -L)
    l = np.array([-.7071,.7071]) + .1*rng.standard_normal(2); l /= np.linalg.norm(l)
    q = np.array([-.23,.23,-.7146,-.4732,.3995]) + .1*np.sqrt([.1,.1,1,1,1])*rng.standard_normal(5); q /= np.linalg.norm(q)
    a, b = X[0], X[1]
    ys = {"linear": nz(a*l[0]+b*l[1]),
          "interactions": nz(a*q[0]+b*q[1]+a*a*q[2]+b*b*q[3]+a*b*q[4]),
          "power ratio": nz((b*l[1])**2/(1+(a*l[0])**3))}
    ys = {k: v+.05*rng.standard_normal(len(v)) for k,v in ys.items()}
    return x[:n], {k:v[:n] for k,v in ys.items()}, lags

if __name__ == "__main__":
    rows = []
    for ar in AR:
        for seed in range(2):
            x, ys, lags = gen(1000, ar, np.random.default_rng(seed))
            for kind, y in ys.items():
                for col in [0,1,3,4,6,7]:
                    L = lags[col]; cand = np.arange(L-15, L+16); s, e = 60, 940
                    B = centred(y[s:e]); vb = (B*B).sum(); d = []; c = []
                    for k in cand:
                        v = x[s-k:e-k, col]; A = centred(v)
                        d.append((A*B).sum()/np.sqrt((A*A).sum()*vb))
                        c.append(abs(np.corrcoef(v, y[s:e])[0,1]))
                    rows.append((kind, ar, "dCor", abs(cand[np.argmax(d)]-L)))
                    rows.append((kind, ar, "CCF", abs(cand[np.argmax(c)]-L)))
            print(ar, seed, flush=True)
    df = pd.DataFrame(rows, columns=["y","ar","method","err"])
    df.to_csv("results/cattaldo_results.csv", index=False)
    print(df.groupby(["method","y"]).err.mean().unstack().round(1))
    print(df.groupby(["method","ar"]).err.mean().unstack().round(1))
