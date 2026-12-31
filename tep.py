import numpy as np, pandas as pd
from core import *
def load(f):
    a = np.loadtxt("te/"+f)
    return a.T if a.shape[0]==52 else a
M = lambda i: i-1
V = lambda i: 40+i
pairs = [("condenser CW -> sep temp", V(11), M(11)), ("condenser CW -> reactor P", V(11), M(7)),
         ("reactor CW -> reactor temp", V(10), M(9)), ("reactor CW -> CW outlet T", V(10), M(21)),
         ("purge valve -> purge flow", V(6), M(10)), ("sep underflow valve -> flow", V(7), M(14))]
L = 10; rows = []; rng = np.random.default_rng(0)
def lags(a, b, s):
    # positive lag: a leads b
    n = len(a); out = []
    for k in range(-L, L+1):
        x = a[L-k:n-L-k]; yy = b[L:n-L]
        out.append(s(x, yy))
    return np.array(out)
cc = lambda x,y: abs(np.corrcoef(x,y)[0,1])
def dc(x,y):
    A, B = centred(x), centred(y); return (A*B).sum()/np.sqrt((A*A).sum()*(B*B).sum())
import sys
for f in sys.argv[1:]:
    X = load(f)
    if f.startswith(("d1",)): X = X[160:]
    for name,i,j in pairs:
        a, b = X[:,i], X[:,j]
        ap, bp = prewhiten(a, b); ap, bp = ap[10:], bp[10:]
        for meth, u, y, s in [("CCF", ap, bp, cc), ("dCor", a, b, dc)]:
            r = lags(u, y, s)
            sur = [lags(u, np.roll(y, rng.integers(50, len(y)-50)), s).max() for _ in range(99 if meth=="CCF" else 19)]
            k = int(r.argmax())-L
            rows.append((f.split(".")[0], name, meth, k*3, r.max() > max(sur) if meth=="dCor" else r.max() > np.quantile(sur, .95)))
df = pd.DataFrame(rows, columns=["file","pair","method","lag_min","significant"])
df.to_csv("results/tep_"+sys.argv[1]+".csv", index=False)
df["v"] = np.where(df.significant, df.lag_min.astype(str), "-")
print(df.pivot_table(index=["pair","method"], columns="file", values="v", aggfunc="first").to_string())
