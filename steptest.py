"""Step-test delay and physics range check."""
import numpy as np
def _half(v):
    v=np.asarray(v,float); base=np.median(v[:5]); sign=1 if np.median(v[-len(v)//10:])>=base else -1
    z=sign*(v-base); top=np.percentile(z,99.5); noise=max(np.std(np.diff(v[:max(20,len(v)//20)])),1e-9)
    def cross(f):
        hit=np.convolve(z>f*top,np.ones(5),"valid")==5
        return int(np.argmax(hit)) if hit.any() else None
    c=[cross(f) for f in (0.1,0.5,0.9)]
    return None if None in c else (c[1],top/noise,c[2]-c[0])
def step_delay(u,y):
    a,b=_half(u),_half(y); n=len(u); w=np.asarray(u,float); m=n//10
    lo,hi=np.median(w[:m]),np.median(w[-m:]); z=(w-lo)/(hi-lo+1e-12)
    state=np.where(z>0.7,1,np.where(z<0.3,0,-1)); state=state[state>=0]
    if not 1<=np.sum(state[1:]!=state[:-1])<=2:return None
    if a is None or b is None or a[1]<10 or b[1]<10:return None
    if a[2]>0.15*n or b[0]<=a[0]:return None
    return b[0]-a[0]
def physics_check(delay_s,volume_l,flow_l_per_s,wall_factor=1.0,slack=0.25):
    expected=volume_l/flow_l_per_s*wall_factor
    return ("within range" if abs(delay_s-expected)<=slack*expected else "outside range"),expected
