# 💳 Fraud Transaction Detection

Detecting fraudulent credit-card transactions in a heavily imbalanced
dataset: **284,807 transactions, only 492 frauds (0.172%)**.

> Predicting "never fraud" gives 99.83% accuracy and catches nothing.
> This project therefore optimises **PR-AUC, precision and recall** —
> the metrics that matter when fraud is rare and missing it is costly.

## Approach

| Step | Detail |
|---|---|
| Data | Credit Card Fraud Detection dataset (OpenML mirror of the Kaggle set); `Time`, `Amount`, PCA features `V1–V28` |
| Split | Stratified 70% train / 15% validation / 15% test |
| Models | Logistic Regression (baseline) vs Random Forest vs XGBoost |
| Imbalance | `class_weight="balanced"` / `scale_pos_weight` |
| Selection | Best validation **PR-AUC**; decision threshold tuned for F1 on validation |
| Reporting | Precision, recall, F1, PR-AUC, ROC-AUC and confusion matrix on the held-out test set |

## Results

_Added after training — see `models/metrics.json` for the full report._

## Run it

```bash
pip install -r requirements.txt
python train.py            # trains, compares, saves best model to models/
python -m streamlit run app.py
python predict.py models/sample_transactions.csv
```

Or train on Google Colab with `notebooks/train_on_colab.ipynb` (CPU runtime is enough).

## Project structure

```
train.py            model comparison + threshold tuning + reports
app.py              Streamlit demo (sample / CSV / manual scoring)
predict.py          batch scoring CLI
src/utils.py        threshold search + risk bands
notebooks/          Colab training notebook
docs/               interview script
tests/              unit tests for the helpers
```

## Limitations

- `V1–V28` are PCA components, so individual predictions cannot be
  explained in raw business terms; feature importance is shown instead.
- The dataset covers two days of European card transactions (2013);
  real systems need drift monitoring and periodic retraining.
- Threshold choice is a business trade-off: higher recall catches more
  fraud but flags more genuine customers for review.
