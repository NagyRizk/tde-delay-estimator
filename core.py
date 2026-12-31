import numpy as np
from scipy.signal import lfilter
N, VEFF, KMAX = 6000, 30.0, 80

def ar(n, rng, a=0.9):
    return lfilter([1], [1, -a], rng.standard_normal(n + 500))[500:] * np.sqrt(1 - a*a)

def flow(kind, n, rng):
    t = np.arange(n)
    if kind == "const": F = np.ones(n)
    elif kind == "step": F = np.where((t//1500) % 2 == 0, 1.5, 0.75)
    elif kind == "ramp": F = np.linspace(0.6, 1.8, n)
    else: F = np.clip(1.1 + 0.35*ar(n, rng, 0.997), 0.55, 2.2)
    return F

def transport(u, F, veff):
    V = np.cumsum(F); Vin = V - veff
    tin = np.interp(Vin, V, np.arange(len(F)))
    D = np.where(Vin >= V[0], np.arange(len(F)) - tin, veff/F[0])
    return np.interp(np.arange(len(F)) - D, np.arange(len(u)), u), D

def lag1(x, tau):
    a = np.exp(-1/tau); return lfilter([1-a], [1, -a], x)

def swinging_door(x, E):
    keep = [0]; i0 = 0; hi, lo = np.inf, -np.inf
    for i in range(1, len(x)):
        dt = i - i0
        hi = min(hi, (x[i]+E-x[i0])/dt); lo = max(lo, (x[i]-E-x[i0])/dt)
        if lo > hi:
            i0 = i-1; keep.append(i0); hi, lo = x[i]+E-x[i0], x[i]-E-x[i0]
    keep.append(len(x)-1)
    return np.interp(np.arange(len(x)), keep, x[keep])

def prewhiten(u, y, p=10):
    X = np.column_stack([u[p-i-1:-i-1] for i in range(p)])
    c = np.linalg.lstsq(X, u[p:], rcond=None)[0]
    h = np.r_[1, -c]
    return lfilter(h, [1], u), lfilter(h, [1], y)

def xcorr(u, y, s, e, K=KMAX):
    b = y[s:e] - y[s:e].mean(); nb = np.linalg.norm(b) + 1e-12
    out = np.empty(K+1)
    for k in range(K+1):
        a = u[s-k:e-k]; a = a - a.mean()
        out[k] = a @ b / (np.linalg.norm(a)*nb + 1e-12)
    return np.abs(out)

def centred(x):
    d = np.abs(x[:, None] - x[None, :])
    return d - d.mean(0) - d.mean(1)[:, None] + d.mean()

def dcor_lags(u, y, s, e, K=KMAX):
    n = e - s
    d = np.abs(u[s-K:e, None] - u[None, s-K:e])
    B = centred(y[s:e]); vb = (B*B).sum()
    out = np.empty(K+1)
    for k in range(K+1):
        a = d[K-k:K-k+n, K-k:K-k+n]
        A = a - a.mean(0) - a.mean(1)[:, None] + a.mean()
        out[k] = np.sqrt(max((A*B).sum(), 0) / np.sqrt((A*A).sum()*vb + 1e-24))
    return out

def viterbi(S, beta=25.0, pen=1.5, jump=8):
    T, K = S.shape
    E = beta*(S - S.max(1, keepdims=True))
    k = np.arange(K); d = k[None, :] - k[:, None]
    trans = -pen*np.abs(d)/jump*2.0
    cost = E[0].copy(); back = np.zeros((T, K), int)
    for t in range(1, T):
        M = cost[:, None] + trans
        back[t] = M.argmax(0); cost = M.max(0) + E[t]
    path = [int(cost.argmax())]
    for t in range(T-1, 0, -1): path.append(int(back[t, path[-1]]))
    return np.array(path[::-1])
