"""Response of mixing-zone pressure to water-only steps, 0912. usage: python pronto_steps.py <unzipped folder>"""
import sys, numpy as np, pandas as pd
from pronto_load import days
d = next(d for n, d, _ in days(sys.argv[1]) if n.startswith("0912"))
x = lambda c: pd.to_numeric(d[c], errors="coerce").interpolate().bfill().rolling(9, center=True, min_periods=1).median().values
w, air, p = x("FT102/OUT.CV") + x("FT104/OUT.CV"), x("FT305/OUT.CV") + x("FT302/OUT.CV"), x("PT417/OUT.CV")
for minute in (58, 158, 169, 198):          # operation-log water-only steps, minutes after 10:00
    s = slice(minute*60 - 90, minute*60 + 300)
    def cross(v, frac):
        a, b = np.median(v[s][:60]), np.median(v[s][-60:]); z = (v[s]-a)/(b-a)
        hit = np.convolve(z > frac, np.ones(5), "valid") == 5     # held for 5 s
        return int(np.argmax(hit)) if hit.any() else None
    dp = np.median(p[s][-60:]) - np.median(p[s][:60]); noise = p[s][:60].std()
    t = [cross(v, f) for v in (w, p) for f in (0.1, 0.5)]
    print(f"{10+minute//60}:{minute%60:02d} water {np.median(w[s][:60]):.2f}->{np.median(w[s][-60:]):.2f} "
          f"air {np.median(air[s][:60]):.0f}->{np.median(air[s][-60:]):.0f} | dP {dp:+.3f} bar, noise {noise:.3f} "
          f"| lag10 {t[2]-t[0]} s, lag50 {t[3]-t[1]} s")
