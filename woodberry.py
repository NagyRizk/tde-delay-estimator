"""Wood-Berry column (2 MVs + 1 disturbance, constant delays), Ts = 0.5 min."""
import numpy as np, pandas as pd
from scipy.signal import lfilter
from core import prewhiten, xcorr
from tank import steps
TS, L = 0.5, 40
G = {(0,0):(12.8,16.7,1),(1,0):(6.6,10.9,7),(0,1):(-18.9,21,3),(1,1):(-19.4,14.4,3),(0,2):(3.8,14.9,8.1),(1,2):(4.9,13.2,3.4)}
rows = []
for seed in range(5):
    rng = np.random.default_rng(seed); n = 6500
    U = np.column_stack([steps(n, rng, .1) for _ in range(3)]); Y = np.zeros((n,2))
    for (i,j),(K,tau,th) in G.items():
        a = np.exp(-TS/tau); d = np.interp(np.arange(n)-th/TS, np.arange(n), U[:,j])
        Y[:,i] += lfilter([0, K*(1-a)], [1,-a], d)
    Y += 0.02*Y.std(0)*rng.standard_normal(Y.shape)
    U, Y = U[500:], Y[500:]
    X = np.column_stack([U[L-k:len(U)-k, j] for j in range(3) for k in range(L+1)])
    for i in range(2):
        y = Y[L:,i]
        own = np.column_stack([Y[L-k:len(Y)-k, i] for k in (1,2)])
        c = np.linalg.lstsq(np.column_stack([own, X]), y, rcond=None)[0][2:].reshape(3, L+1)
        for j in range(3):
            truth = G[(i,j)][2]
            a, b = prewhiten(U[:,j], Y[:,i])
            ccf = xcorr(a, b, L, len(a), L).argmax()*TS
            w = np.abs(c[j]); joint = np.argmax(w > 0.3*w.max())*TS
            rows += [(f"y{i+1}-u{j+1}", truth, "pairwise CCF", ccf), (f"y{i+1}-u{j+1}", truth, "joint ARX", joint)]
df = pd.DataFrame(rows, columns=["pair","true_min","method","est_min"]); df.to_csv("results/wood_berry.csv", index=False)
print(df.groupby(["pair","true_min","method"]).est_min.mean().unstack().round(1))
print((df.est_min-df.true_min).abs().groupby(df.method).mean().round(2))
