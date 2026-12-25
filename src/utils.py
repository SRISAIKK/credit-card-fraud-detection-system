"""Small helpers shared by training and the demo app."""

from __future__ import annotations

import numpy as np
from sklearn.metrics import f1_score


def best_threshold(y_true, probabilities) -> float:
    """Threshold maximising F1 (searched on validation data only)."""
    y_true = np.asarray(y_true)
    probabilities = np.asarray(probabilities)
    candidates = np.unique(np.quantile(probabilities, np.linspace(0.5, 0.999, 200)))
    best_t, best_f1 = 0.5, -1.0
    for t in candidates:
        f1 = f1_score(y_true, (probabilities >= t).astype(int), zero_division=0)
        if f1 > best_f1:
            best_t, best_f1 = float(t), float(f1)
    return best_t


def risk_band(probability: float, threshold: float) -> str:
    """Human-readable risk label for a fraud probability."""
    if probability >= max(threshold, 0.8):
        return "HIGH RISK - block / verify immediately"
    if probability >= threshold:
        return "SUSPICIOUS - flag for review"
    if probability >= threshold / 2:
        return "LOW-MEDIUM - monitor"
    return "LOW RISK - likely genuine"
