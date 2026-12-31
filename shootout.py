"""Untested methods vs the current three on single-pair data. python shootout.py  (resumable)"""
import os, sys, time, warnings, numpy as np, pandas as pd
from scipy.signal import lfilter
from scipy.spatial import cKDTree
from scipy.special import digamma
from sklearn.linear_model import lasso_path
from dtf import _grid, _project, _arx_setup, _arx_parts, _score
from core import prewhiten, xcorr, dcor_lags
from tank import simulate
warnings.filterwarnings("ignore")
K, N, rng = 60, 1500, np.random.default_rng(1)
z = lambda v: (v-v.mean())/(v.std()+1e-12)

def arx(u, y):
    s, Q, ry = _arx_setup(y, K); return _score(_arx_parts(u, s, Q, K), ry)
def ccf(u, y):
    a, b = prewhiten(u, y); return xcorr(a, b, K, len(u)-K, K)
def dcor(u, y):
    s, Q, ry = _arx_setup(y, K); return dcor_lags(u, np.r_[np.zeros(s), ry], 500, 900, K)
def gcc_phat(u, y):
    n = 2*len(u); c = np.conj(np.fft.rfft(np.diff(u), n))*np.fft.rfft(np.diff(y), n)
    return np.abs(np.fft.irfft(c/(np.abs(c)+1e-9), n))[:K+1]
def oe_sopdt_z(u, y):          # second order + zero, output error (Steiglitz-McBride), delay scan
    out = []
    for k in range(K+1):
        ud = np.r_[np.zeros(k), u[:len(u)-k]]; A = np.array([1.0, 0, 0]); best = np.inf
        for _ in range(4):
            uf, yf = lfilter([1], A, ud), lfilter([1], A, y)
            X = np.column_stack([-yf[K+1:-1], -yf[K:-2], uf[K+2:], uf[K+1:-1]])
            th = np.linalg.lstsq(X, yf[K+2:], rcond=None)[0]
            r = np.roots([1, th[0], th[1]]); r = np.where(np.abs(r) > .995, .995/np.conj(r), r); A = np.real(np.poly(r))
            sim = lfilter(th[2:], A, ud); best = min(best, np.sum((y-sim)[K:]**2))
        out.append(-best)
    out = np.array(out); return (out-out.min())/(np.sum(y[K:]**2)+1e-12)
def sparse_fir(u, y):          # lasso on lagged input after removing output history
    s, Q, ry = _arx_setup(y, K, 3); R = _arx_parts(u, s, Q, K)
    _, c, _ = lasso_path(R/(R.std()+1e-12), ry/(ry.std()+1e-12), n_alphas=30, eps=.02)
    first = np.argmax((np.abs(c) > 0).any(0)); return np.abs(c[:, min(first+4, c.shape[1]-1)])
def _knn_info(x, yv, c=None, k=5):
    pts = [x[:, None], yv[:, None]] + ([c] if c is not None else [])
    J = np.hstack(pts); d = cKDTree(J).query(J, k+1, p=np.inf)[0][:, -1] - 1e-12
    cnt = lambda M: cKDTree(M).query_ball_point(M, d, p=np.inf, return_length=True)
    if c is None: return digamma(k)+digamma(len(x))-np.mean(digamma(cnt(pts[0]))+digamma(cnt(pts[1])))
    a, b = np.hstack([pts[0], c]), np.hstack([pts[1], c])
    return digamma(k)-np.mean(digamma(cnt(a))+digamma(cnt(b))-digamma(cnt(c)))
def _info(u, y, cond):
    u, y = z(u), z(y); i = np.arange(K+2, K+802)
    c = np.column_stack([y[i-1], y[i-2]]) if cond else None
    return np.array([_knn_info(u[i-k], y[i], c) for k in range(K+1)])
def mutual_info(u, y): return _info(u, y, False)
def transfer_entropy(u, y): return _info(u, y, True)

METHODS = [arx, ccf, dcor, gcc_phat, oe_sopdt_z, sparse_fir, mutual_info, transfer_entropy]

def data(case, seed):
    """u, y, true delay in samples (None = unrelated)."""
    if case in ("constant flow", "closed loop + setpoint", "compressed", "independent noise"):
        u, y, F, r, D = simulate(case, seed)
        if case in ("constant flow", "independent noise"):
            return u[:N], y[:N], None if case == "independent noise" else float(np.median(D))
        V, g, tg = _grid(F); t = np.arange(len(u))          # same flow correction as dtf.py, full record
        u, y = np.interp(tg, t, u), np.interp(tg, t, y)
        if case.startswith("closed"): u = _project(u, np.interp(tg, t, r))
        return u, y, lambda k: float(np.median(np.abs(t - np.interp(V-k, V, t) - D)[200:-200]))
    g = np.random.default_rng(seed); u = np.repeat(g.normal(size=200), g.integers(5, 30, 200))[:N]
    ud = np.r_[np.zeros(19), u[:-19]]; f = lambda x, a: lfilter([1-a], [1, -a], x)
    if case == "nonlinear": y = f(ud**2, .8)
    else: y = 2*f(ud, .93) - f(ud, .6)          # inverse response: first moves the wrong way
    return u, y + 0.05*y.std()*g.normal(size=N), 19.0

ACC = ["constant flow", "closed loop + setpoint", "compressed", "inverse response", "nonlinear"]
JOBS = [(c, s, False) for s in range(200, 210) for c in ACC] + [("independent noise", s, True) for s in range(200, 230)]
if __name__ == "__main__":
    OUT, t0 = "results/shootout.csv", time.time()
    done = set(map(tuple, pd.read_csv(OUT)[["method", "case", "seed"]].values)) if os.path.exists(OUT) else set()
    for m in METHODS:
        for case, seed, null in JOBS:
            if (m.__name__, case, seed) in done or (null and m in (mutual_info, transfer_entropy, oe_sopdt_z) and seed >= 220): continue
            if time.time()-t0 > 265: sys.exit("rerun (%s)" % m.__name__)
            u, y, D = data(case, seed); u, y = z(u), z(y); t = time.time(); s = m(u, y); sec = time.time()-t
            rep = np.nan
            if null:           # 19 circular-shift surrogates, same gate for every method
                rep = float(s.max() > max(m(np.roll(u, rng.integers(150, N-150)), y).max() for _ in range(19)))
            pd.DataFrame([dict(method=m.__name__, case=case, seed=seed, lag=int(np.argmax(s)),
                err=None if D is None else D(int(np.argmax(s))) if callable(D) else abs(int(np.argmax(s))-D), false=rep, sec=sec)]).to_csv(
                OUT, mode="a", header=not os.path.exists(OUT), index=False)
    d = pd.read_csv(OUT)
    print((d[d.case != "independent noise"].pivot_table(index="method", columns="case", values="err", aggfunc="median")).to_string())
    g = d.groupby("method"); print(pd.DataFrame({"false_%": 100*g.false.mean(), "null_runs": g.false.count(), "sec": g.sec.median()}).round(2).to_string())
    n = d[d.case == "independent noise"].pivot(index="seed", columns="method", values="false")
    print("2 of (arx, ccf, dcor) false %:", round(100*(n[["arx","ccf","dcor"]].sum(1) >= 2).mean(), 1),
          "| any of 3:", round(100*(n[["arx","ccf","dcor"]].sum(1) >= 1).mean(), 1))
