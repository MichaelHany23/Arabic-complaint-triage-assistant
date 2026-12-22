"""Post-hoc temperature scaling and Expected Calibration Error (ECE) for OR decision inputs."""

from __future__ import annotations

import numpy as np
from scipy.optimize import minimize
from scipy.special import expit, logit


def _safe_logit(probs: np.ndarray, eps: float = 1e-6) -> np.ndarray:
    clipped = np.clip(probs, eps, 1.0 - eps)
    return logit(clipped)


class TemperatureScaler:
    """Per-label temperature scaling minimizing binary cross-entropy on a validation split."""

    def __init__(self) -> None:
        self.temperatures_: np.ndarray | None = None

    def fit_from_logits(self, logits: np.ndarray, y_true: np.ndarray) -> TemperatureScaler:
        logits_arr = np.asarray(logits, dtype=np.float64)
        y_arr = np.asarray(y_true, dtype=np.float64)
        n_classes = logits_arr.shape[1]
        temps = np.ones(n_classes, dtype=np.float64)

        for k in range(n_classes):
            z_k = logits_arr[:, k]
            y_k = y_arr[:, k]
            if len(np.unique(y_k)) < 2:
                temps[k] = 1.0
                continue

            def _nll(log_t: np.ndarray) -> float:
                t = float(np.exp(log_t[0]))
                scaled = z_k / t
                # Numerically stable binary cross-entropy: max(x, 0) - x*y + log(1 + exp(-|x|))
                loss = np.maximum(scaled, 0.0) - scaled * y_k + np.log1p(np.exp(-np.abs(scaled)))
                return float(np.mean(loss))

            res = minimize(_nll, x0=np.array([0.0]), method="L-BFGS-B", bounds=[(-2.0, 2.5)])
            temps[k] = float(np.exp(res.x[0]))

        self.temperatures_ = temps
        return self

    def fit_from_probs(self, probs: np.ndarray, y_true: np.ndarray) -> TemperatureScaler:
        return self.fit_from_logits(_safe_logit(np.asarray(probs, dtype=np.float64)), y_true)

    def transform_logits(self, logits: np.ndarray) -> np.ndarray:
        logits_arr = np.asarray(logits, dtype=np.float64)
        if self.temperatures_ is None:
            return expit(logits_arr)
        return expit(logits_arr / self.temperatures_[None, :])

    def transform_probs(self, probs: np.ndarray) -> np.ndarray:
        return self.transform_logits(_safe_logit(np.asarray(probs, dtype=np.float64)))


def compute_ece(y_true: np.ndarray, y_prob: np.ndarray, n_bins: int = 10) -> float:
    """Compute macro-averaged Expected Calibration Error across binary relevance heads."""
    yt = np.asarray(y_true, dtype=np.float64)
    yp = np.asarray(y_prob, dtype=np.float64)
    bins = np.linspace(0.0, 1.0, n_bins + 1)
    class_eces: list[float] = []

    for k in range(yt.shape[1]):
        p_k = yp[:, k]
        y_k = yt[:, k]
        ece_k = 0.0
        n = len(y_k)
        for b in range(n_bins):
            if b == n_bins - 1:
                mask = (p_k >= bins[b]) & (p_k <= bins[b + 1])
            else:
                mask = (p_k >= bins[b]) & (p_k < bins[b + 1])
            if not np.any(mask):
                continue
            avg_conf = float(np.mean(p_k[mask]))
            avg_acc = float(np.mean(y_k[mask]))
            ece_k += (np.sum(mask) / n) * abs(avg_acc - avg_conf)
        class_eces.append(ece_k)

    return float(np.mean(class_eces))
