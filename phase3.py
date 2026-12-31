import numpy as np, time
from core import *
from scipy.cluster.hierarchy import linkage, fcluster
from scipy.spatial.distance import squareform
from sklearn.cross_decomposition import PLSRegression
from tigramite import data_processing as pp
from tigramite.pcmci import PCMCI
from tigramite.independence_tests.parcorr import ParCorr
names = ["u0","A","B","C","d","P","Q","Z"]
TRUE = {(0,1):10,(1,2):16,(2,3):8,(3,1):30,(4,5):5,(4,6):20}
L = 45; n = 6000

def sim(kind, seed):
    rng = np.random.default_rng(seed); m = n+500
    F = flow(kind, m, rng); V = np.cumsum(F); t = np.arange(m)
    D = {e: t - np.interp(V-v, V, t) for e, v in TRUE.items()}
    x = np.zeros((m, 8)); x[:,0] = ar(m,rng,.8); x[:,4] = ar(m,rng,.8); x[:,7] = ar(m,rng,.9)
    a = np.exp(-1/3)
    gain = {(0,1):1.0,(1,2):1.0,(2,3):1.0,(3,1):0.35,(4,5):1.0,(4,6):1.0}
    for i in range(80, m):
        for j in (1,2,3,5,6):
            inp = 0.0
            for (s,d_), g in gain.items():
                if d_ == j:
                    z = i - D[(s,d_)][i]; lo = int(z); w = z-lo
                    inp += g*((1-w)*x[lo,s] + w*x[min(lo+1,i-1),s])
            x[i,j] = a*x[i-1,j] + (1-a)*inp + 0.12*rng.standard_normal()
    x, F = x[500:], F[500:]
    tags = np.column_stack([x[:,j] + 0.08*x[:,j].std()*rng.standard_normal(n) for j in range(8) for _ in range(5)])
    return tags, F

def to_volume(X, F):
    V = np.cumsum(F); g = np.arange(V[0], V[-1], 1.0); t = np.arange(len(F))
    tg = np.interp(g, V, t)
    return np.column_stack([np.interp(tg, t, X[:,i]) for i in range(X.shape[1])])

def cluster(X):
    C = np.corrcoef(X.T); d = np.clip(1-np.abs(C), 0, None); np.fill_diagonal(d, 0)
    lab = fcluster(linkage(squareform((d+d.T)/2, checks=False), "average"), 0.03, "distance")
    reps = []
    for c in np.unique(lab):
        idx = np.where(lab==c)[0]; reps.append(idx[np.abs(C[np.ix_(idx,idx)]).mean(1).argmax()])
    return sorted(reps)

def pairwise(R, rng):
    out = {}
    for i in range(R.shape[1]):
        for j in range(R.shape[1]):
            if i==j: continue
            a,b = prewhiten(R[:,i], R[:,j]); c = xcorr(a,b,100,len(a),L)
            sur = [xcorr(a, np.roll(b, rng.integers(200,len(b)-200)),100,len(a),L).max() for _ in range(39)]
            if c[1:].max() > max(sur) and c.argmax() > 0: out[(i,j)] = int(c.argmax())
    return out

def lagmat(R):
    return np.column_stack([R[L-k:len(R)-k, i] for i in range(R.shape[1]) for k in range(1,L+1)])

def plsload(R):
    out = {}; p = R.shape[1]
    Z = (R-R.mean(0))/R.std(0); X = lagmat(Z)
    for j in range(p):
        keep = np.ones(p*L, bool); keep[j*L:(j+1)*L] = False
        m = PLSRegression(5, scale=False).fit(X[:,keep], Z[L:,j])
        s = (m.x_loadings_**2) @ m.y_loadings_[0]**2
        src = [i for i in range(p) if i!=j]
        S = s.reshape(p-1, L); tot = S.max(1)
        for q,i in enumerate(src):
            if tot[q] > 0.5*tot.max(): out[(i,j)] = int(S[q].argmax())+1
    return out

def grouplasso(R, lam=0.03):
    out = {}; p = R.shape[1]
    Z = (R-R.mean(0))/R.std(0); X = lagmat(Z); N_ = len(X)
    Xo = np.column_stack([Z[L-k:len(Z)-k] for k in (1,2,3)])   # own lags
    for j in range(p):
        own = np.column_stack([Z[L-k:len(Z)-k, j] for k in (1,2,3)]); y = Z[L:,j]
        Q = np.linalg.qr(own)[0]
        keep = [i for i in range(p) if i!=j]
        A = X[:, np.concatenate([np.arange(i*L,(i+1)*L) for i in keep])]
        A = A - Q@(Q.T@A); r = y - Q@(Q.T@y); r = r/r.std()
        G = A.T@A/N_; h = A.T@r/N_; step = 1/np.linalg.eigvalsh(G)[-1]
        w = np.zeros(len(h)); z = w; tk = 1
        for _ in range(600):
            v = (z - step*(G@z - h)).reshape(p-1, L)
            nr = np.linalg.norm(v,axis=1,keepdims=True)
            wn = (v*np.clip(1-step*lam/(nr+1e-12),0,None)).ravel()
            tn = (1+np.sqrt(1+4*tk*tk))/2; z = wn+(tk-1)/tn*(wn-w); w, tk = wn, tn
        W = np.abs(w.reshape(p-1,L))
        for q,i in enumerate(keep):
            if W[q].max() > 0.02: out[(i,j)] = int(W[q].argmax())+1
    return out

def pcmci(R):
    pc = PCMCI(pp.DataFrame(R.copy()), cond_ind_test=ParCorr(), verbosity=0)
    r = pc.run_pcmci(tau_min=1, tau_max=L, pc_alpha=0.01)
    out = {}
    for i in range(R.shape[1]):
        for j in range(R.shape[1]):
            if i==j: continue
            p, v = r["p_matrix"][i,j,1:], np.abs(r["val_matrix"][i,j,1:])
            if (p<1e-4).any() and v.max()>0.07: out[(i,j)] = int(np.where(p<1e-4, v, 0).argmax())+1
    return out

def score(pred, truth):
    tp = [e for e in pred if e in truth]
    prec = len(tp)/max(len(pred),1); rec = len(tp)/len(truth)
    mae = np.mean([abs(pred[e]-truth[e]) for e in tp]) if tp else np.nan
    return prec, rec, mae

if __name__ == "__main__":
    res = {}; reps_log = []
    for case, kind, warpit in [("constant flow","const",False),("variable flow, raw time","rand",False),("variable flow, warped","rand",True)]:
        for seed in range(3):
            tags, F = sim(kind, seed)
            if warpit: tags = to_volume(tags, F)
            reps = cluster(tags); units = [r//5 for r in reps]; reps_log.append(units)
            R = tags[:,reps]
            truth = TRUE if (warpit or kind=="const") else {e: v/np.median(F) for e,v in TRUE.items()}
            truth = {(units.index(s),units.index(d)):v for (s,d),v in truth.items() if s in units and d in units}
            for name, fn in [("pairwise CCF", lambda r: pairwise(r, np.random.default_rng(seed))),
                             ("PLS-load", plsload), ("group lasso", grouplasso), ("PCMCI", pcmci)]:
                t0=time.time(); pred = fn(R); res.setdefault((case,name),[]).append((*score(pred,truth), time.time()-t0))
                if case=="variable flow, warped" and seed==0:
                    print(name, {f"{names[units[i]]}>{names[units[j]]}":k for (i,j),k in pred.items()})
        for (c,m),v in res.items():
            if c==case:
                a = np.nanmean(v,0); print(f"{c:26s}{m:14s} precision {a[0]:.2f} recall {a[1]:.2f} lagMAE {a[2]:.1f} sec {a[3]:.1f}", flush=True)
    print("clusters found", reps_log)
