"""Plant cases on synthetic data. Lags in samples. usage: python test_cases.py"""
import numpy as np
from scipy.signal import lfilter
from dtf import analyze
from fouling import volume_check
N = 6000
t = np.arange(N)
def lp(x, a=0.85): return lfilter([1-a], [1, -a], x)

def run(name, seed):
    g = np.random.default_rng(seed)
    u = np.repeat(g.normal(size=N), g.integers(5, 30, N))[:N]
    d = lambda k: np.interp(t-k, t, u)
    F = None
    if name == "too short": x = d(0.4)
    elif name == "single path": x = d(19)
    elif name == "bypass": x = 0.3*d(5) + 0.7*d(30)
    elif name == "recycle": x = 0.7*d(10) + 0.3*d(35)
    elif name == "laminar":          # residence-time distribution, mean 30
        k = np.arange(15, 120); E = 1.0/k**3
        x = lfilter(np.r_[np.zeros(15), E/E.sum()], [1], u)
    else:                            # clean or fouling, with varying flow
        F = 1 + 0.4*np.sin(2*np.pi*t/1700); V = np.cumsum(F)
        vol = np.linspace(30, 21 if name == "fouling" else 30, N)
        x = np.interp(np.interp(V-vol, V, t), t, u)
    y = lp(x); y = y + 0.1*y.std()*g.normal(size=N)
    return analyze(u, y, F, kmax=60, seed=seed)

if __name__ == "__main__":
    for name in ["single path", "too short", "bypass", "recycle", "laminar", "clean, varying flow", "fouling"]:
        for seed in range(5):
            r = run(name, seed); v = volume_check(r["volume"])
            print("%-20s %d %-10s lag %2d first %s%s" % (name, seed, r["verdict"], r["lag"], r["first_arrival"],
                  "" if v is None else " volume %+.0f%% warn=%s" % (100*v["change"], v["warn"])), flush=True)
