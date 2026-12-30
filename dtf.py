"""Delay estimation with flow warping, tracking and evidence checks."""
import numpy as np
from core import prewhiten,xcorr,viterbi,dcor_lags
def compression_factor(x,output=True):
    eps=1e-9*(np.std(x)+1e-12); straight=np.abs(np.diff(x,2))<=eps
    if not output: straight &= np.abs(np.diff(x)[1:])>eps
    return len(x)/max(len(x)-int(straight.sum()),1)
def _grid(F):
    V=np.cumsum(F/np.mean(F)); g=np.arange(V[0],V[-1],1.0)
    return V,g,np.interp(g,V,np.arange(len(F)))
def _project(u,r,L=150):
    X=np.column_stack([np.ones(len(r)-L)]+[r[L-k:len(r)-k] for k in range(L)])
    c=np.linalg.lstsq(X,u[L:],rcond=None)[0]; return np.r_[np.full(L,u.mean()),X@c]
def iaaft(x,rng,iters=30):
    amp,val=np.abs(np.fft.rfft(x)),np.sort(x); s=rng.permutation(x)
    for _ in range(iters):
        s=np.fft.irfft(amp*np.exp(1j*np.angle(np.fft.rfft(s))),len(x)); s=val[np.argsort(np.argsort(s))]
    return s
def _arx_setup(y,kmax,na=10):
    s=max(kmax,na); n=len(y)
    Q=np.linalg.qr(np.column_stack([np.ones(n-s)]+[y[s-i:n-i] for i in range(1,na+1)]))[0]
    return s,Q,y[s:]-Q@(Q.T@y[s:])
def _arx_parts(u,s,Q,kmax):
    U=np.column_stack([u[s-k:len(u)-k] for k in range(kmax+1)]); return U-Q@(Q.T@U)
def _score(R,r): return (R.T@r)**2/((R*R).sum(0)*(r@r)+1e-24)
def _test(obs,sur): return float((1+sum(m>=obs.max() for m in sur))/(len(sur)+1))
def bank(u,y,kmax,rng,nsur=99,ndc=400):
    s,Q,ry=_arx_setup(y,kmax); R=_arx_parts(u,s,Q,kmax); arx=_score(R,ry)
    surs=[iaaft(u,rng) for _ in range(nsur)]
    out={"ARX":(int(arx.argmax()),_test(arx,[_score(_arx_parts(z,s,Q,kmax),ry).max() for z in surs]))}
    ap,bp=prewhiten(u,y); m=len(u); cc=xcorr(ap,bp,kmax,m-kmax,kmax)
    out["CCF"]=(int(cc.argmax()),_test(cc,[xcorr(prewhiten(z,y)[0],prewhiten(z,y)[1],kmax,m-kmax,kmax).max() for z in surs]))
    full_y=np.r_[np.zeros(s),ry]; w=min(ndc,m-s)
    act=np.convolve(np.abs(np.diff(u,prepend=u[0])),np.ones(w),"valid"); a=s+int(act[s:].argmax()); e=a+w
    dc=dcor_lags(u,full_y,a,e,kmax)
    out["dCor"]=(int(dc.argmax()),_test(dc,[dcor_lags(z,full_y,a,e,kmax).max() for z in surs[:19]]))
    n=len(ry); b=max(50,2*kmax); G=[]
    for _ in range(200):
        i=(rng.integers(0,n-b,n//b)[:,None]+np.arange(b)).ravel(); G.append(int(_score(R[i],ry[i]).argmax()))
    return out,tuple(np.percentile(G,[2.5,97.5]))
def analyze(u,y,flow=None,setpoint=None,kmax=80,window=300,step=50,seed=0):
    u,y=np.asarray(u,float),np.asarray(y,float); n=len(u); t=np.arange(n)
    if n<kmax+window+200: raise ValueError("need at least %d samples"%(kmax+window+200))
    if np.std(u)==0 or np.std(y)==0: raise ValueError("input or output is constant")
    F=np.ones(n) if flow is None else np.asarray(flow,float)
    if not np.all(np.isfinite(np.r_[u,y,F])) or np.any(F<=0): raise ValueError("values must be finite and flow positive")
    cf=max(compression_factor(u,False),compression_factor(y)); V,g,tg=_grid(F)
    uv,yv=np.interp(tg,t,u),np.interp(tg,t,y); used_sp=setpoint is not None and np.std(setpoint)>1e-9
    a,b=( _project(uv,np.interp(tg,t,np.asarray(setpoint,float))),yv) if used_sp else (uv,yv)
    m=len(g); rng=np.random.default_rng(seed); methods,ci=bank(a,b,kmax,rng)
    ap,bp=prewhiten(a,b); passed={k:lag for k,(lag,p) in methods.items() if p<=0.05}
    groups=[[n for n,l in passed.items() if abs(l-c)<=max(2,0.1*c)] for c in passed.values()]
    agree=max(groups,key=len,default=[]); pick=agree if len(agree)>=2 else (["ARX"] if "ARX" in passed else list(passed)[:1])
    if used_sp: agree,pick=[],["CCF"] if "CCF" in passed else []
    significant=bool(passed) and bool(pick); k_static=int(round(np.median([passed[n] for n in pick]))) if pick else methods["ARX"][0]
    ends=np.arange(kmax+window+20,m,step); path=viterbi(np.array([xcorr(ap,bp,e-window,e,kmax) for e in ends]))
    def to_time(kv): return t-np.interp(V-kv,V,t)
    D_static=to_time(np.full(n,float(k_static))); D_track=D_static if used_sp else to_time(np.interp(V,g[ends-window//2],path))
    up,yp=prewhiten(y,u); reverse=xcorr(up,yp,kmax,m-kmax,kmax); forward=xcorr(ap,bp,kmax,m-kmax,kmax)
    feedback=bool(k_static<=1 or reverse.max()>max(4/np.sqrt(m),0.7*forward.max()))
    gap=float(np.median(np.abs(D_track-D_static))); tol=max(2.0,0.1*float(np.median(D_static))); reasons=[]
    if not significant: reasons.append("no method beats IAAFT surrogates")
    if cf>3: reasons.append("data look compressed or flat (factor %.0f)"%cf)
    if feedback and not used_sp: reasons.append("delay at or below 1 sample, or output leading input: feedback or sampling too coarse")
    if used_sp: reasons.append("closed loop: lag is from CCF on the setpoint-driven part only")
    elif significant and len(agree)<2: reasons.append("fewer than two significant methods agree")
    flat_sp=setpoint is not None and not used_sp
    if flat_sp: reasons.append("setpoint is flat: no excitation to separate plant from controller")
    edge=k_static>=0.9*kmax
    if edge: reasons.append("peak at the edge of the search window")
    if "dCor" in passed and "ARX" not in agree and "dCor" not in agree: reasons.append("only nonlinear evidence differs from linear: check the scatter plot")
    if gap>tol: reasons.append("static and tracked estimates differ by %.1f samples: drift or multiple paths"%gap)
    if not significant or flat_sp or edge or cf>3 or (feedback and not used_sp): verdict="Unclear"
    elif reasons: verdict="Review"
    else: verdict="Consistent"
    return dict(verdict=verdict,reasons=reasons,static=D_static,tracked=D_track,compression=cf,used_setpoint=used_sp,methods=methods,lag=k_static,ci=ci)
