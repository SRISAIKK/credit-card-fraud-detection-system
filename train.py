"""Train and compare fraud-detection models.

Dataset: Credit Card Fraud Detection (284,807 transactions, 492 frauds,
0.172% positive class). Loaded from data/creditcard.csv if present,
otherwise fetched from OpenML (data_id=1597), which mirrors the Kaggle set.

Models compared: Logistic Regression (baseline), Random Forest, XGBoost.
Selection metric: PR-AUC on validation (accuracy is useless at 0.172%
fraud -- predicting "never fraud" scores 99.83%). The decision threshold
is tuned for F1 on validation, then everything is reported once on test.
"""

from __future__ import annotations

import json
from pathlib import Path

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    average_precision_score, confusion_matrix, f1_score, precision_score,
    recall_score, roc_auc_score, PrecisionRecallDisplay,
    ConfusionMatrixDisplay,
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from src.utils import best_threshold

ROOT = Path(__file__).resolve().parent
DATA_CSV = ROOT / "data" / "creditcard.csv"
MODELS_DIR = ROOT / "models"
RANDOM_STATE = 42


def load_data() -> pd.DataFrame:
    if DATA_CSV.exists():
        df = pd.read_csv(DATA_CSV)
    else:
        from sklearn.datasets import fetch_openml
        bunch = fetch_openml(data_id=1597, as_frame=True)
        df = bunch.frame.rename(columns={"Class": "Class"})
        df["Class"] = df["Class"].astype(int)
    return df


def build_models(y_train: pd.Series) -> dict:
    neg, pos = (y_train == 0).sum(), (y_train == 1).sum()
    models = {
        "logistic_regression": Pipeline([
            ("scaler", StandardScaler()),
            ("clf", LogisticRegression(max_iter=1000, class_weight="balanced")),
        ]),
        "random_forest": RandomForestClassifier(
            n_estimators=300, class_weight="balanced_subsample",
            n_jobs=-1, random_state=RANDOM_STATE),
    }
    try:
        from xgboost import XGBClassifier
        models["xgboost"] = XGBClassifier(
            n_estimators=400, max_depth=5, learning_rate=0.05,
            subsample=0.9, colsample_bytree=0.9,
            scale_pos_weight=neg / pos, eval_metric="aucpr",
            n_jobs=-1, random_state=RANDOM_STATE)
    except ImportError:
        from sklearn.ensemble import HistGradientBoostingClassifier
        models["hist_gradient_boosting"] = HistGradientBoostingClassifier(
            max_iter=400, learning_rate=0.05, class_weight="balanced",
            random_state=RANDOM_STATE)
    return models


def main() -> None:
    MODELS_DIR.mkdir(exist_ok=True)
    df = load_data()
    features = [c for c in df.columns if c != "Class"]
    X, y = df[features], df["Class"].astype(int)
    print(f"Rows: {len(df):,}  Fraud: {y.sum():,} ({y.mean()*100:.3f}%)")

    X_tmp, X_test, y_tmp, y_test = train_test_split(
        X, y, test_size=0.15, stratify=y, random_state=RANDOM_STATE)
    X_train, X_val, y_train, y_val = train_test_split(
        X_tmp, y_tmp, test_size=0.1765, stratify=y_tmp,
        random_state=RANDOM_STATE)  # ~70/15/15 overall
    print(f"Train {len(X_train):,}  Val {len(X_val):,}  Test {len(X_test):,}")

    results, fitted = {}, {}
    for name, model in build_models(y_train).items():
        print(f"Training {name} ...")
        model.fit(X_train, y_train)
        val_proba = model.predict_proba(X_val)[:, 1]
        results[name] = {
            "val_pr_auc": float(average_precision_score(y_val, val_proba)),
            "val_roc_auc": float(roc_auc_score(y_val, val_proba)),
        }
        fitted[name] = model
        print(f"  val PR-AUC {results[name]['val_pr_auc']:.4f}  "
              f"ROC-AUC {results[name]['val_roc_auc']:.4f}")

    best_name = max(results, key=lambda n: results[n]["val_pr_auc"])
    best = fitted[best_name]
    threshold = best_threshold(y_val, best.predict_proba(X_val)[:, 1])
    print(f"Best model: {best_name}  threshold (val F1): {threshold:.3f}")

    test_proba = best.predict_proba(X_test)[:, 1]
    test_pred = (test_proba >= threshold).astype(int)
    metrics = {
        "best_model": best_name,
        "threshold": float(threshold),
        "models": results,
        "test": {
            "pr_auc": float(average_precision_score(y_test, test_proba)),
            "roc_auc": float(roc_auc_score(y_test, test_proba)),
            "precision": float(precision_score(y_test, test_pred)),
            "recall": float(recall_score(y_test, test_pred)),
            "f1": float(f1_score(y_test, test_pred)),
            "confusion_matrix": confusion_matrix(y_test, test_pred).tolist(),
            "test_rows": int(len(y_test)),
            "test_frauds": int(y_test.sum()),
        },
        "dataset_rows": int(len(df)),
        "dataset_frauds": int(y.sum()),
        "features": features,
    }
    print(json.dumps(metrics["test"], indent=2))

    joblib.dump(best, MODELS_DIR / "best_model.joblib")
    (MODELS_DIR / "metrics.json").write_text(json.dumps(metrics, indent=2))

    # Sample transactions for the demo app (mix of fraud + genuine).
    sample = pd.concat([
        X_test[y_test == 1].head(10).assign(Class=1),
        X_test[y_test == 0].head(10).assign(Class=0),
    ]).sample(frac=1, random_state=RANDOM_STATE)
    sample.to_csv(MODELS_DIR / "sample_transactions.csv", index=False)

    fig, ax = plt.subplots(figsize=(6, 5))
    PrecisionRecallDisplay.from_predictions(y_test, test_proba, ax=ax)
    ax.set_title(f"Precision-Recall curve ({best_name}, test)")
    fig.tight_layout(); fig.savefig(MODELS_DIR / "pr_curve.png", dpi=150)

    fig, ax = plt.subplots(figsize=(5, 4))
    ConfusionMatrixDisplay(confusion_matrix(y_test, test_pred),
                           display_labels=["Genuine", "Fraud"]).plot(ax=ax)
    ax.set_title("Confusion matrix (test)")
    fig.tight_layout(); fig.savefig(MODELS_DIR / "confusion_matrix.png", dpi=150)

    importances = getattr(best, "feature_importances_", None)
    if importances is not None:
        order = np.argsort(importances)[::-1][:15]
        fig, ax = plt.subplots(figsize=(7, 5))
        ax.barh([features[i] for i in order][::-1], importances[order][::-1])
        ax.set_title(f"Top feature importances ({best_name})")
        fig.tight_layout()
        fig.savefig(MODELS_DIR / "feature_importance.png", dpi=150)

    print(f"Saved model, metrics and plots to {MODELS_DIR}/")


if __name__ == "__main__":
    main()
