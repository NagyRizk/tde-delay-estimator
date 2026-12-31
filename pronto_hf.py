"""Lags between PRONTO 5 kHz pressure sensors. usage: python pronto_hf.py <folder holding the .mat files>"""
import sys, glob, numpy as np, pandas as pd
from scipy.io import loadmat
from scipy.signal import butter, sosfiltfilt, resample_poly
TAGS = ["B14","B13","B12","B11","B10","B20","B08","B09","B05"]   # flow order, column order of process_pressure.m
PAIRS = [(i, i+1) for i in range(8)] + [(2, 8), (0, 8)]
FS = 200
BANDS = {"slow 0.02-0.5 Hz": (0.02, 0.5, 15.0), "fast 1-20 Hz": (1, 20, 3.0)}   # low, high, max lag s

def scan(a, b, K):
    """Correlation of b(t) with a(t-k), k=-K..K; positive k means b is later (downstream)."""
    n = len(a); m = 1 << int(np.ceil(np.log2(2*n)))
    c = np.fft.irfft(np.conj(np.fft.rfft(a-a.mean(), m))*np.fft.rfft(b-b.mean(), m), m)
    return np.r_[c[-K:], c[:K+1]] / (np.linalg.norm(a-a.mean())*np.linalg.norm(b-b.mean()) + 1e-12)

rows, rng = [], np.random.default_rng(0)
for f in sorted(glob.glob(sys.argv[1] + "/**/*.mat", recursive=True)):
    m = loadmat(f)
    if "pressure" not in m: continue
    x = resample_poly(m["pressure"], FS, 5000, axis=0, padtype="line")
    case = f.split("/")[-1][:-4]
    print(case, "mean barg", dict(zip(TAGS, x.mean(0).round(3))))
    print(case, "std  bar ", dict(zip(TAGS, x.std(0).round(3))))
    for band, (lo, hi, maxlag) in BANDS.items():
        y = sosfiltfilt(butter(3, [lo, hi], "bandpass", fs=FS, output="sos"), x, axis=0)
        K = int(maxlag*FS)
        for i, j in PAIRS:
            a, b = y[:, i], y[:, j]
            r = scan(a, b, K); k = int(np.abs(r).argmax())
            sur = [np.abs(scan(a, np.roll(b, rng.integers(K+FS, len(b)-K-FS)), K)).max() for _ in range(99)]
            part = [(int(np.abs(scan(p, q, K)).argmax())-K)/FS for p, q in zip(np.array_split(a, 3), np.array_split(b, 3))]
            rows.append((case, band, TAGS[i]+">"+TAGS[j], (k-K)/FS, r[k], bool(abs(r[k]) > np.quantile(sur, .99)),
                         max(part)-min(part), abs(k-K) >= 0.95*K))
df = pd.DataFrame(rows, columns="case band pair lag_s corr significant spread_over_thirds_s at_edge".split())
df.to_csv("results/pronto_hf.csv", index=False)
for band, g in df.groupby("band", sort=False):
    print("\n", band)
    for v in ["lag_s", "corr", "spread_over_thirds_s"]:
        print(v); print(g.pivot(index="pair", columns="case", values=v).round(2).to_string())
    print("significant", g.significant.sum(), "of", len(g), "| at edge", g.at_edge.sum())
