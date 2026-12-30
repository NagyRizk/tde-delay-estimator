"""Candidate delay estimators used by the interactive app."""
import numpy as np
from scipy.signal import lfilter
from scipy.spatial import cKDTree
from scipy.special import digamma
from sklearn.linear_model import lasso_path
from dtf import _grid,_project,_arx_setup,_arx_parts,_score
from core import prewhiten,xcorr,dcor_lags
K=60
z=lambda v:(v-v.mean())/(v.std()+1e-12)
def arx(u,y):
 s,Q,ry=_arx_setup(y,K); return _score(_arx_parts(u,s,Q,K),ry)
def ccf(u,y):
 a,b=prewhiten(u,y); return xcorr(a,b,K,len(u)-K,K)
def dcor(u,y):
 s,Q,ry=_arx_setup(y,K); return dcor_lags(u,np.r_[np.zeros(s),ry],500,900,K)
def gcc_phat(u,y):
 n=2*len(u); c=np.conj(np.fft.rfft(np.diff(u),n))*np.fft.rfft(np.diff(y),n)
 return np.abs(np.fft.irfft(c/(np.abs(c)+1e-9),n))[:K+1]
def oe_sopdt_z(u,y):
 out=[]
 for k in range(K+1):
  ud=np.r_[np.zeros(k),u[:len(u)-k]]; A=np.array([1.,0,0]); best=np.inf
  for _ in range(4):
   uf,yf=lfilter([1],A,ud),lfilter([1],A,y)
   X=np.column_stack([-yf[K+1:-1],-yf[K:-2],uf[K+2:],uf[K+1:-1]])
   th=np.linalg.lstsq(X,yf[K+2:],rcond=None)[0]; roots=np.roots([1,th[0],th[1]])
   roots=np.where(np.abs(roots)>.995,.995/np.conj(roots),roots); A=np.real(np.poly(roots))
   sim=lfilter(th[2:],A,ud); best=min(best,np.sum((y-sim)[K:]**2))
  out.append(-best)
 out=np.array(out); return (out-out.min())/(np.sum(y[K:]**2)+1e-12)
def sparse_fir(u,y):
 s,Q,ry=_arx_setup(y,K,3); R=_arx_parts(u,s,Q,K)
 _,c,_=lasso_path(R/(R.std()+1e-12),ry/(ry.std()+1e-12),n_alphas=30,eps=.02)
 first=np.argmax((np.abs(c)>0).any(0)); return np.abs(c[:,min(first+4,c.shape[1]-1)])
def _knn_info(x,yv,c=None,k=5):
 pts=[x[:,None],yv[:,None]]+([c] if c is not None else [])
 J=np.hstack(pts); d=cKDTree(J).query(J,k+1,p=np.inf)[0][:,-1]-1e-12
 cnt=lambda M:cKDTree(M).query_ball_point(M,d,p=np.inf,return_length=True)
 if c is None:return digamma(k)+digamma(len(x))-np.mean(digamma(cnt(pts[0]))+digamma(cnt(pts[1])))
 a,b=np.hstack([pts[0],c]),np.hstack([pts[1],c])
 return digamma(k)-np.mean(digamma(cnt(a))+digamma(cnt(b))-digamma(cnt(c)))
def _info(u,y,cond):
 u,y=z(u),z(y); i=np.arange(K+2,K+802); c=np.column_stack([y[i-1],y[i-2]]) if cond else None
 return np.array([_knn_info(u[i-k],y[i],c) for k in range(K+1)])
def mutual_info(u,y):return _info(u,y,False)
def transfer_entropy(u,y):return _info(u,y,True)
METHODS=[arx,ccf,dcor,gcc_phat,oe_sopdt_z,sparse_fir,mutual_info,transfer_entropy]
