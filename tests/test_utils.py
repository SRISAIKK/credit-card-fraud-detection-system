import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.utils import best_threshold, risk_band


def test_risk_band_high():
    assert "HIGH" in risk_band(0.95, 0.5)


def test_risk_band_low():
    assert "LOW RISK" in risk_band(0.01, 0.5)


def test_best_threshold_separates():
    y = [0, 0, 0, 1, 1, 1]
    p = [0.05, 0.1, 0.2, 0.8, 0.9, 0.95]
    t = best_threshold(y, p)
    assert 0.2 < t <= 0.8
