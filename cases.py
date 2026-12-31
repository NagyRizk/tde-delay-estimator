"""Synthetic cases with true-delay labels. Interval 1 min. python cases.py writes them to data_synth/."""
import os, numpy as np, pandas as pd
from scipy.signal import lfilter
CASES = ["linear","short delay","large delay","nonlinear","step transients","high noise",
         "single step","missing samples","multiple inputs","changing flow","weak excitation","operating change"]
KMAX = {c: (200 if c == "large delay" else 60) for c in CASES}
N = 6000
def make(case, seed=0):
    """DataFrame: minute, u, y, true_delay (and u2 or flow where relevant)."""
    g = np.random.default_rng(seed); t = np.arange(N)
    hold = (150, 400) if case == "step transients" else (5, 30)
    mk = lambda: (np.where(t % 3000 < 1000, 0.0, 1.0) if case == "single step" else np.repeat(g.normal(size=N), g.integers(*hold, N))[:N])
    u = mk(); d = {"short delay": 2, "large delay": 150}.get(case, 19); D = np.full(N, float(d))
    lag = lambda x, k: np.interp(t-k, t, x)
    f = lambda x, a: lfilter([1-a], [1, -a], x)
    extra = {}
    if case == "weak excitation": u = 0.03*np.repeat(g.normal(size=N), 500)[:N] + 0.01*g.normal(size=N)
    if case == "changing flow":
        F = 1 + 0.5*np.sin(2*np.pi*t/1700); V = np.cumsum(F); x = np.interp(V-19, V, u)
        D = t - np.interp(V-19, V, t); extra["flow"] = F
    else:
        if case == "operating change": D[t % 3000 >= 1500] = 35
        x = lag(u, D)
    if case == "nonlinear": x = x**2
    y = f(x, 0.85)
    if case == "operating change": y[t % 3000 >= 1500] *= 2
    if case == "multiple inputs": u2 = mk(); y = y + f(lag(u2, 41), 0.9); extra["u2"] = u2
    noise = {"high noise": 1.0, "weak excitation": 0.05}.get(case, 0.1)
    ref = y.std() if case != "weak excitation" else 1.0
    y = y + noise*ref*f(g.normal(size=N), 0.5)*1.7
    df = pd.DataFrame({"minute": t, "u": u, "y": y, **extra, "true_delay": D})
    if case == "missing samples":
        for c in ("u", "y"): df.loc[g.random(N) < 0.1, c] = np.nan
    return df
if __name__ == "__main__":
    os.makedirs("data_synth", exist_ok=True)
    for c in CASES: make(c).to_csv("data_synth/%s.csv" % c.replace(" ", "_"), index=False, float_format="%.5g")
