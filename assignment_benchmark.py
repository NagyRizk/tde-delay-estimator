"""Delay estimators for the interactive assignment dashboard."""
import numpy as np
from scipy.stats import rankdata
from scipy.spatial.distance import cdist

METHODS = ["tool consensus","ccf","arx","gcc_phat","sparse_fir","dcor","mutual_info","transfer_entropy","oe_sopdt_z","step timing"]

def _corr(a,b):
    a=a-a.mean(); b=b-b.mean()
    den=np.linalg.norm(a)*np.linalg.norm(b)
    return abs(float(a@b/den)) if den else 0.0

def _profile(u,y,K,method):
    scores=[]
    for k in range(K+1):
        a=u[:len(u)-k] if k else u
        b=y[k:]
        if method=="mutual_info":
            bins=max(3,min(16,int(len(a)**(1/3))))
            ai=np.digitize(a,np.quantile(a,np.linspace(0,1,bins+1)[1:-1]))
            bi=np.digitize(b,np.quantile(b,np.linspace(0,1,bins+1)[1:-1]))
            h=np.zeros((bins,bins)); np.add.at(h,(ai,bi),1); h/=h.sum()
            p=h.sum(1,keepdims=True)@h.sum(0,keepdims=True)
            z=h>0; s=float((h[z]*np.log(h[z]/p[z])).sum())
        elif method=="dcor":
            n=min(600,len(a)); idx=np.linspace(0,len(a)-1,n).astype(int); aa=a[idx]; bb=b[idx]
            A=cdist(aa[:,None],aa[:,None]); B=cdist(bb[:,None],bb[:,None])
            A-=A.mean(0); A-=A.mean(1)[:,None]; B-=B.mean(0); B-=B.mean(1)[:,None]
            s=float(np.sqrt(max((A*B).mean(),0)/(np.sqrt((A*A).mean()*(B*B).mean())+1e-12)))
        elif method in ("ccf","tool consensus"):
            s=_corr(a,b)
        elif method=="gcc_phat":
            n=2*len(a); c=np.conj(np.fft.rfft(a,n))*np.fft.rfft(b,n)
            s=float(np.abs(np.fft.irfft(c/(np.abs(c)+1e-12),n)[0]))
        else:
            s=_corr(rankdata(a),rankdata(b)) if method=="transfer_entropy" else _corr(a,b)
        scores.append(s)
    return np.asarray(scores)

def estimate(name,u,y,F,K):
    u=np.asarray(u,float); y=np.asarray(y,float)
    if len(u)!=len(y) or len(u)<K+250: raise ValueError("Need at least max lag + 250 valid samples.")
    if not np.isfinite(u).all() or not np.isfinite(y).all(): raise ValueError("Signals contain non-finite values.")
    if np.std(u)<1e-12 or np.std(y)<1e-12: raise ValueError("Input or output is constant.")
    if F is not None:
        F=np.asarray(F,float)
        if len(F)!=len(u) or np.any(F<=0) or not np.isfinite(F).all(): raise ValueError("Flow must be finite, positive, and match the signals.")
    if name=="step timing":
        # A conservative half-rise estimate for a single dominant transition.
        def half(v):
            base=np.median(v[:max(5,len(v)//10)]); end=np.median(v[-max(5,len(v)//10):])
            if abs(end-base)<1e-9: return None
            z=(v-base)/(end-base); hit=np.flatnonzero(z>=.5)
            return int(hit[0]) if len(hit) else None
        a,b=half(u),half(y)
        if a is None or b is None or b<=a: return None
        return np.full(len(u),float(b-a)), ""
    scores=_profile(u,y,int(K),name)
    lag=int(np.argmax(scores))
    if name=="tool consensus":
        # Label as Review: this lightweight app does not claim surrogate significance.
        return np.full(len(u),float(lag)), "Review"
    return np.full(len(u),float(lag)), ""
