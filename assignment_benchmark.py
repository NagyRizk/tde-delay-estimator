"""Every method on every case: 5 noise seeds x 2 separate time windows. Resumable."""
import os, sys, time, numpy as np, pandas as pd
import shootout as S
from dtf import analyze, _grid
from steptest import step_delay
from cases import make, CASES, KMAX
METHODS = ["step timing","ccf","gcc_phat","arx","oe_sopdt_z","sparse_fir","dcor","mutual_info","transfer_entropy","tool consensus"]

def estimate(name, u, y, F, K):
    """(delay per sample in minutes, verdict) or None when the method does not apply."""
    n = len(u); t = np.arange(n)
    if name == "tool consensus":
        o = analyze(u, y, F, kmax=K); return o["tracked"], o["verdict"]
    if name == "step timing":
        k = step_delay(u, y); return None if k is None else (np.full(n, float(k)), "")
    S.K = K
    if F is not None:
        V, g, tg = _grid(F); u, y = np.interp(tg, t, u), np.interp(tg, t, y)
    k = int(np.argmax(getattr(S, name)(S.z(u), S.z(y))))
    return (np.full(n, float(k)) if F is None else t - np.interp(V-k, V, t)), ""

if __name__ == "__main__":
    OUT, t0 = "results/assignment.csv", time.time()
    done = set(map(tuple, pd.read_csv(OUT)[["method","case","seed","window"]].values)) if os.path.exists(OUT) else set()
    for m in METHODS:
        for c in CASES:
            for seed in range(300, 305):
                for w in (0, 1):
                    if (m, c, seed, w) in done: continue
                    if time.time()-t0 > 240: sys.exit("rerun: %d done, at %s" % (len(done), m))
                    df = make(c, seed).interpolate(limit_direction="both").iloc[w*3000:(w+1)*3000]
                    F = df.flow.values if "flow" in df else None
                    s = time.time(); r = estimate(m, df.u.values, df.y.values, F, KMAX[c]); sec = time.time()-s
                    err = None if r is None else float(np.median(np.abs(r[0]-df.true_delay.values)[200:-200]))
                    pd.DataFrame([dict(method=m, case=c, seed=seed, window=w, err=err, sec=sec,
                        verdict="unsupported" if r is None else r[1])]).to_csv(OUT, mode="a", header=not os.path.exists(OUT), index=False)
                    done.add((m, c, seed, w))
    print("complete", len(done))
