"""Score transactions from a CSV file: python predict.py transactions.csv"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import joblib
import pandas as pd

ROOT = Path(__file__).resolve().parent


def main() -> None:
    if len(sys.argv) < 2:
        raise SystemExit("Usage: python predict.py <transactions.csv>")
    model = joblib.load(ROOT / "models" / "best_model.joblib")
    metrics = json.loads((ROOT / "models" / "metrics.json").read_text())
    data = pd.read_csv(sys.argv[1])
    probabilities = model.predict_proba(data[metrics["features"]])[:, 1]
    data["fraud_probability"] = probabilities.round(4)
    data["flagged"] = (probabilities >= metrics["threshold"]).astype(int)
    print(data[["Amount", "fraud_probability", "flagged"]].to_string(index=False))
    print(f"Flagged {data['flagged'].sum()} of {len(data)} transactions.")


if __name__ == "__main__":
    main()
