"""Streamlit demo: score a transaction for fraud probability."""

from __future__ import annotations

import json
from pathlib import Path

import joblib
import pandas as pd
import streamlit as st

from src.utils import risk_band

ROOT = Path(__file__).resolve().parent
MODEL_PATH = ROOT / "models" / "best_model.joblib"
METRICS_PATH = ROOT / "models" / "metrics.json"
SAMPLES_PATH = ROOT / "models" / "sample_transactions.csv"

st.set_page_config(page_title="Fraud Transaction Detection", page_icon="💳")
st.title("💳 Fraud Transaction Detection")
st.caption("Logistic Regression vs Random Forest vs XGBoost on 284,807 "
           "transactions (0.172% fraud). Best model selected by PR-AUC.")

if not MODEL_PATH.exists():
    st.warning("Trained model not found. Run `python train.py` first "
               "(or the Colab notebook) and place best_model.joblib + "
               "metrics.json in the models/ folder.")
    st.stop()

model = joblib.load(MODEL_PATH)
metrics = json.loads(METRICS_PATH.read_text())
features, threshold = metrics["features"], metrics["threshold"]
test = metrics["test"]

c1, c2, c3, c4 = st.columns(4)
c1.metric("Best model", metrics["best_model"])
c2.metric("Test PR-AUC", f"{test['pr_auc']:.3f}")
c3.metric("Fraud recall", f"{test['recall']*100:.1f}%")
c4.metric("Precision", f"{test['precision']*100:.1f}%")

st.subheader("Score a transaction")
mode = st.radio("Input method",
                ["Sample transaction", "Upload CSV", "Manual entry"],
                horizontal=True)
row = None

if mode == "Sample transaction" and SAMPLES_PATH.exists():
    samples = pd.read_csv(SAMPLES_PATH)
    idx = st.selectbox("Pick a sample (true label hidden until scored)",
                       range(len(samples)),
                       format_func=lambda i: f"Sample {i+1} - Amount {samples.iloc[i]['Amount']:.2f}")
    row = samples.iloc[[idx]][features]
    true_label = int(samples.iloc[idx]["Class"])
elif mode == "Upload CSV":
    uploaded = st.file_uploader("CSV with Time, V1-V28, Amount columns", type="csv")
    if uploaded is not None:
        data = pd.read_csv(uploaded)
        if set(features).issubset(data.columns):
            row = data[features]
            true_label = None
        else:
            st.error(f"CSV must contain columns: {features}")
else:
    values = {"Time": st.number_input("Time (seconds)", 0.0, 200000.0, 50000.0),
              "Amount": st.number_input("Amount", 0.0, 30000.0, 100.0)}
    with st.expander("PCA features V1-V28 (advanced)"):
        for i in range(1, 29):
            values[f"V{i}"] = st.slider(f"V{i}", -10.0, 10.0, 0.0, 0.1)
    row = pd.DataFrame([values])[features]
    true_label = None

if row is not None and st.button("Check fraud risk", type="primary"):
    probabilities = model.predict_proba(row)[:, 1]
    for i, p in enumerate(probabilities):
        st.progress(float(p), text=f"Fraud probability: {p*100:.1f}%")
        st.write(f"**{risk_band(float(p), threshold)}** "
                 f"(decision threshold {threshold:.2f})")
        if mode == "Sample transaction":
            st.write(f"True label: **{'FRAUD' if true_label else 'Genuine'}**")

importance_img = ROOT / "models" / "feature_importance.png"
if importance_img.exists():
    st.subheader("What drives the model?")
    st.image(str(importance_img))
    st.caption("V1-V28 are PCA-transformed features (original fields are "
               "confidential), so importance shows which components matter, "
               "not raw customer attributes.")
