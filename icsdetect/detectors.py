"""Attack detectors.

ResidualCUSUM   model-based: a nonlinear observer predicts the next sensor
                value from the plant model and the sent command; a two-sided
                CUSUM watches the normalized innovation for mean shifts. With a
                private watermark on the command, replayed sensor data no
                longer carries the watermark's effect, the observer drifts away
                from it, and the CUSUM fires.
NoveltyDetector data-driven: Local Outlier Factor on sliding-window features
                of the historian data, trained only on attack-free runs.

Every detector is fitted on attack-free traces and returns one boolean alarm
per sample.
"""

from __future__ import annotations

import numpy as np
from sklearn.neighbors import LocalOutlierFactor
from sklearn.preprocessing import StandardScaler

from .plant import TankParams, Trace

WARMUP_S = 20.0


def innovations(trace: Trace, gain: float = 0.02) -> np.ndarray:
    """One-step-ahead prediction errors of a fixed-gain nonlinear observer."""
    p: TankParams = trace.params
    x = trace.y[0]
    r = np.zeros_like(trace.y)
    for i in range(1, len(trace.y)):
        x_pred = x + p.dt * (p.q_max * trace.u[i - 1] - p.k_out * np.sqrt(max(x, 0.0))) / p.area
        r[i] = trace.y[i] - x_pred
        x = x_pred + gain * r[i]
    return r


def _warm(trace: Trace) -> int:
    return int(WARMUP_S / trace.params.dt)


class ResidualCUSUM:
    name = "Residual CUSUM"

    def __init__(self, drift: float = 0.5, threshold: float = 15.0, gain: float = 0.02):
        self.drift, self.threshold, self.gain = drift, threshold, gain
        self.sigma = 1.0

    def fit(self, traces: list[Trace]) -> "ResidualCUSUM":
        self.sigma = float(np.std(np.concatenate([innovations(t, self.gain)[_warm(t):] for t in traces])))
        return self

    def statistic(self, trace: Trace) -> np.ndarray:
        z = innovations(trace, self.gain) / self.sigma
        g_pos = g_neg = 0.0
        out = np.zeros_like(z)
        for i in range(_warm(trace), len(z)):
            g_pos = max(0.0, g_pos + z[i] - self.drift)
            g_neg = max(0.0, g_neg - z[i] - self.drift)
            out[i] = max(g_pos, g_neg)
        return out

    def alarms(self, trace: Trace) -> np.ndarray:
        return self.statistic(trace) > self.threshold


def window_features(trace: Trace, window: int = 50, stride: int = 10) -> tuple[np.ndarray, np.ndarray]:
    """Features over sliding windows; returns (features, index of each window's last sample)."""
    feats, ends = [], []
    tt = np.arange(window) * trace.params.dt
    for end in range(_warm(trace) + window, len(trace.y) + 1, stride):
        sl = slice(end - window, end)
        y, u, ref = trace.y[sl], trace.u[sl], trace.ref[sl]
        feats.append([
            y.mean(), u.mean(), y.std(), u.std(), np.polyfit(tt, y, 1)[0], (ref - y).mean(), ref.mean(),
        ])
        ends.append(end - 1)
    return np.asarray(feats), np.asarray(ends)


class NoveltyDetector:
    """Local Outlier Factor on standardized window features.

    Fitted on one set of attack-free traces; the alarm threshold is set from a
    second, held-out set (110% of the largest score seen there), so the
    threshold is not tuned on the data the model memorized. An alarm needs
    `consecutive` anomalous windows in a row.
    """

    name = "Local Outlier Factor"

    def __init__(self, n_neighbors: int = 20, margin: float = 1.1, consecutive: int = 3):
        self.scaler = StandardScaler()
        self.model = LocalOutlierFactor(n_neighbors=n_neighbors, novelty=True)
        self.margin, self.consecutive = margin, consecutive
        self.cut = np.inf

    def _score(self, trace: Trace) -> tuple[np.ndarray, np.ndarray]:
        feats, ends = window_features(trace)
        return -self.model.score_samples(self.scaler.transform(feats)), ends

    def fit(self, traces: list[Trace], holdout: list[Trace]) -> "NoveltyDetector":
        x = np.vstack([window_features(t)[0] for t in traces])
        self.model.fit(self.scaler.fit_transform(x))
        self.cut = self.margin * max(self._score(t)[0].max() for t in holdout)
        return self

    def alarms(self, trace: Trace) -> np.ndarray:
        scores, ends = self._score(trace)
        run, out = 0, np.zeros(len(trace.y), dtype=bool)
        for score, end in zip(scores, ends):
            run = run + 1 if score > self.cut else 0
            if run >= self.consecutive:
                out[end] = True
        return out
