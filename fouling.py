"""Warn when the apparent hold-up volume (delay x flow) falls and stays low. A warning, not a diagnosis."""
import numpy as np

def volume_check(volume, baseline=None, limit=0.10):
    """volume: analyze()['volume']. baseline: clean value; default is the first quarter of the record."""
    if volume is None or len(volume) < 8: return None
    n = len(volume)//4
    base = float(np.median(volume[:n])) if baseline is None else float(baseline)
    recent = volume[-n:]
    change = float(np.median(recent))/base - 1
    warn = bool(np.percentile(recent, 75) < (1-limit)*base)   # sustained, not one dip
    return dict(baseline=base, recent=float(np.median(recent)), change=change, warn=warn)
