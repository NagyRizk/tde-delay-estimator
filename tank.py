"""Heated tank plus exit pipe. Ts = 10 s, flow in m3/min, delay from the flow integral."""
import numpy as np
from core import swinging_door
TS, VTANK, VPIPE, N = 1/6, 1.5, 3.0, 6000

def steps(n, rng, p):
    """Random step signal."""
    lv = rng.standard_normal(n); i = np.maximum.accumulate(np.where(rng.random(n) < p, np.arange(n), 0))
    return lv[i]

def simulate(case, seed):
    rng = np.random.default_rng(seed); n = N+500; t = np.arange(n)
    F = np.ones(n)
    if case in ("flow drop", "closed loop + setpoint", "closed loop, flat", "compressed"):
        F = np.where((t//1500) % 2 == 0, 1.5, 0.5)
    if case in ("ramp and sine", "drifting volume", "independent noise"):
        F = 1.0 + 0.35*np.sin(2*np.pi*t/1700) + 0.15*np.sin(2*np.pi*t/430)
    vp = np.linspace(2.25, 4.5, n) if case == "drifting volume" else np.full(n, VPIPE)
    V = np.cumsum(F)*TS
    D = np.where(V-vp >= V[0], t - np.interp(V-vp, V, t), vp/F/TS)
    closed = case.startswith("closed")
    r = np.where((t//1) >= 0, steps(n, rng, 0.01), 0) if case == "closed loop + setpoint" else np.zeros(n)
    u = steps(n, rng, 0.08) if not closed else np.zeros(n)
    dist = np.zeros(n); T = np.zeros(n); y = np.zeros(n); integ = 0.0
    for i in range(1, n):
        dist[i] = 0.97*dist[i-1] + 0.05*rng.standard_normal()
        a = np.exp(-F[i]*TS/VTANK)
        T[i] = a*T[i-1] + (1-a)*(u[i-1]/F[i] + dist[i])
        z = max(i - D[i], 0); lo = int(z); w = z-lo
        y[i] = (1-w)*T[lo] + w*T[min(lo+1, i)] + 0.02*rng.standard_normal()
        if closed:
            e = r[i] - y[i]; integ += e*TS
            u[i] = 0.15*e + 0.03*integ + 0.02*rng.standard_normal()
    if case == "independent noise": u = steps(n, rng, 0.08)
    if case == "compressed":
        u, y = swinging_door(u, 0.3*u.std()), swinging_door(y, 0.3*y.std())
    s = slice(500, None)
    return u[s], y[s], F[s], r[s], D[s]
