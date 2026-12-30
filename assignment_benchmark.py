"""Estimator adapter used by the app."""
import numpy as np
import shootout as S
from dtf import analyze,_grid
from steptest import step_delay
METHODS=["step timing","ccf","gcc_phat","arx","oe_sopdt_z","sparse_fir","dcor","mutual_info","transfer_entropy","tool consensus"]
def estimate(name,u,y,F,K):
 n=len(u); t=np.arange(n)
 if name=="tool consensus":
  o=analyze(u,y,F,kmax=K); return o["tracked"],o["verdict"]
 if name=="step timing":
  k=step_delay(u,y); return None if k is None else (np.full(n,float(k)),"")
 S.K=K
 if F is not None:
  V,g,tg=_grid(F); u,y=np.interp(tg,t,u),np.interp(tg,t,y)
 k=int(np.argmax(getattr(S,name)(S.z(u),S.z(y))))
 return (np.full(n,float(k)) if F is None else t-np.interp(V-k,V,t)),""
