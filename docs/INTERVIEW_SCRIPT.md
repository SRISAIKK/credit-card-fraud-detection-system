# Interview script — Fraud Transaction Detection

## 60-second explanation
"I built a fraud-detection system on 284,807 card transactions where only
492 — 0.172% — are fraud. Because accuracy is meaningless at that
imbalance, I compared Logistic Regression, Random Forest and XGBoost
using PR-AUC on a validation set, handled imbalance with class weights,
tuned the decision threshold for F1, and reported precision/recall on a
held-out test set. The best model is served in a Streamlit demo that
scores a transaction and shows a fraud probability with a risk band."

## Likely questions
**Why not accuracy?** Predicting all-genuine scores 99.83% and catches
zero fraud. PR-AUC/precision/recall measure performance on the rare class.

**How did you handle imbalance?** Stratified splits so every set keeps
0.172% fraud; class_weight balanced / scale_pos_weight so fraud errors
cost more; threshold tuned instead of using 0.5 blindly.

**Why threshold tuning?** 0.5 is arbitrary. The operating point trades
missed fraud (recall) against false alarms (precision) — a business
decision, so I chose the F1-best point on validation and report both.

**What are V1–V28?** PCA-transformed features; originals are
confidential. That limits per-transaction explanation, so I show global
feature importance.

**SMOTE?** I used class weighting instead — SMOTE on PCA features can
create unrealistic synthetic frauds and risks leakage if applied before
splitting. Weighting is simpler and safer here.

**Production concerns?** Latency (score in milliseconds), drift as fraud
patterns change, monitoring precision/recall on reviewed alerts,
retraining schedule, and a review queue for flagged transactions.
