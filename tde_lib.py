"""Shared delay-estimator library. Lag L aligns x[k-L] with y[k]."""
import numpy as np
from scipy.stats import rankdata

def pairs(x, y, L, k0, k1):
    k = np.arange(k0, k1)
    return x[k - L], y[k]

def _pearson(a, b):
    a = a - a.mean(); b = b - b.mean()
    d = np.sqrt((a * a).sum() * (b * b).sum())
    return abs((a * b).sum() / d) if d > 0 else 0.0

def _spearman(a, b):
    return _pearson(rankdata(a), rankdata(b))

def _mi(a, b, bins):
    qa = np.digitize(a, np.quantile(a, np.linspace(0, 1, bins + 1)[1:-1]))
    qb = np.digitize(b, np.quantile(b, np.linspace(0, 1, bins + 1)[1:-1]))
    h = np.zeros((bins, bins)); np.add.at(h, (qa, qb), 1); h /= h.sum()
    pa, pb = h.sum(1, keepdims=True), h.sum(0, keepdims=True)
    nz = h > 0
    return float((h[nz] * np.log(h[nz] / (pa @ pb)[nz])).sum())

def _ucenter(d):
    n = d.shape[0]
    A = d - d.sum(1, keepdims=True) / (n - 2) - d.sum(0, keepdims=True) / (n - 2) + d.sum() / ((n - 1) * (n - 2))
    np.fill_diagonal(A, 0)
    return A

def _dcor_u(a, b):
    A = _ucenter(np.abs(a[:, None] - a[None, :]))
    B = _ucenter(np.abs(b[:, None] - b[None, :]))
    vab, va, vb = (A * B).sum(), (A * A).sum(), (B * B).sum()
    if va > 0 and vb > 0:
        return float(np.sqrt(abs(vab) / np.sqrt(va * vb)))
    return 0.0

def whiten(x, y, p=4):
    X = np.column_stack([x[p-i-1:len(x)-i-1] for i in range(p)])
    c, *_ = np.linalg.lstsq(X, x[p:], rcond=None)
    def f(s):
        Z = np.column_stack([s[p-i-1:len(s)-i-1] for i in range(p)])
        r = np.zeros(len(s)); r[p:] = s[p:] - Z @ c
        return r
    return f(x), f(y)

def profile(method, x, y, lags, k0, k1, rng=None, dcor_cap=1500):
    n = k1-k0
    sub = None
    if method.startswith("dCorr") and n > dcor_cap:
        sub = np.sort((rng or np.random.default_rng(0)).choice(n, dcor_cap, replace=False))
    if method.endswith("-PW"):
        x, y = whiten(x, y)
    base = method.replace("-PW", "")
    bins = int(np.clip(round(n**(1/3)), 3, 16))
    out = []
    for L in lags:
        a, b = pairs(x, y, L, k0, k1)
        if base == "Pearson": s = _pearson(a, b)
        elif base == "Spearman": s = _spearman(a, b)
        elif base == "MI": s = _mi(a, b, bins)
        elif base == "dCorr": s = _dcor_u(a[sub], b[sub]) if sub is not None else _dcor_u(a, b)
        out.append(s)
    return np.array(out)

def arx_profile(x, y, lags, k0, k1, na=2, nb=3):
    out = []
    ks = np.arange(max(k0, na), k1)
    for L in lags:
        cols = [y[ks-i] for i in range(1, na+1)] + [x[ks-L-j] for j in range(nb)]
        X = np.column_stack(cols); target = y[ks]
        th, *_ = np.linalg.lstsq(X, target, rcond=None)
        out.append(-np.log(np.mean((target-X@th)**2)+1e-300))
    return np.array(out)

def estimate(method, x, y, lags, k0, k1, rng=None):
    lags = np.asarray(lags)
    scores = arx_profile(x, y, lags, k0, k1) if method == "ARX" else profile(method, x, y, lags, k0, k1, rng)
    return int(lags[np.argmax(scores)]), scores
