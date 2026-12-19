"""Stand-in for B's models.py: plain z-scores against nominal ranges, smoothed."""
import math

from schemas import FEATURES, NOMINAL

ALPHA = 0.5
_ema = {}


def reset():
    _ema.clear()


def score_tick(readings):
    out = {}
    for r in readings:
        u = r["universe_id"]
        z2 = 0.0
        for f in FEATURES:
            mean, std = NOMINAL[f]
            z2 += ((r[f] - mean) / std) ** 2
        raw = math.sqrt(z2 / len(FEATURES))
        anomaly = 1.0 - math.exp(-((raw / 2.2) ** 2.5))
        anomaly = ALPHA * anomaly + (1 - ALPHA) * _ema.get(u, anomaly)
        _ema[u] = anomaly
        out[u] = {"stability": round(100.0 * (1.0 - anomaly), 2), "anomaly": round(anomaly, 3)}
    return out
