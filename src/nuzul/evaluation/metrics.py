"""Evaluation metrics, bootstrap confidence intervals, and dated LLM token economics."""

from __future__ import annotations

from typing import Any

import numpy as np
from sklearn.metrics import accuracy_score, brier_score_loss, f1_score, hamming_loss

from nuzul.models.calibration import compute_ece


def evaluate_multilabel_predictions(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    category_slugs: list[str],
    thresholds: np.ndarray | float = 0.5,
    n_bootstrap: int = 1000,
    seed: int = 42,
) -> dict[str, Any]:
    """Compute full predictive + calibration scorecard with 95% bootstrap CIs."""
    yt = np.asarray(y_true, dtype=np.int32)
    yp = np.asarray(y_prob, dtype=np.float64)
    if np.ndim(thresholds) == 0:
        thresh_vec = np.full(yt.shape[1], float(thresholds))
    else:
        thresh_vec = np.asarray(thresholds, dtype=np.float64)

    y_pred = (yp >= thresh_vec[None, :]).astype(np.int32)

    macro_f1 = float(f1_score(yt, y_pred, average="macro", zero_division=0))
    micro_f1 = float(f1_score(yt, y_pred, average="micro", zero_division=0))
    per_class_vals = f1_score(yt, y_pred, average=None, zero_division=0)
    per_class_f1 = {slug: float(per_class_vals[i]) for i, slug in enumerate(category_slugs)}
    exact_match = float(accuracy_score(yt, y_pred))
    h_loss = float(hamming_loss(yt, y_pred))
    ece = compute_ece(yt, yp)
    briers = [float(brier_score_loss(yt[:, k], yp[:, k])) for k in range(yt.shape[1])]

    # Non-parametric bootstrap 95% confidence interval for Macro-F1
    rng = np.random.default_rng(seed)
    n = len(yt)
    boot_scores: list[float] = []
    if n >= 5 and n_bootstrap > 0:
        for _ in range(n_bootstrap):
            idx = rng.integers(0, n, size=n)
            boot_scores.append(
                float(f1_score(yt[idx], y_pred[idx], average="macro", zero_division=0))
            )
        ci_low, ci_high = np.percentile(boot_scores, [2.5, 97.5])
    else:
        ci_low, ci_high = macro_f1, macro_f1

    return {
        "macro_f1": macro_f1,
        "macro_f1_ci95": [float(ci_low), float(ci_high)],
        "micro_f1": micro_f1,
        "exact_match": exact_match,
        "hamming_loss": h_loss,
        "ece": ece,
        "mean_brier": float(np.mean(briers)),
        "per_class_f1": per_class_f1,
    }


def compute_list_price_usd_per_1k(
    total_input_tokens: int,
    total_output_tokens: int,
    n_reviews: int,
    input_usd_per_1m: float,
    output_usd_per_1m: float,
) -> dict[str, float]:
    """Compute honest list-price USD per 1,000 tickets from measured token telemetry."""
    if n_reviews <= 0:
        return {"avg_input_tokens": 0.0, "avg_output_tokens": 0.0, "usd_per_1k_reviews": 0.0}
    avg_in = total_input_tokens / n_reviews
    avg_out = total_output_tokens / n_reviews
    cost_per_review = (avg_in * input_usd_per_1m + avg_out * output_usd_per_1m) / 1_000_000.0
    return {
        "avg_input_tokens": round(avg_in, 1),
        "avg_output_tokens": round(avg_out, 1),
        "usd_per_1k_reviews": round(cost_per_review * 1000.0, 4),
    }
