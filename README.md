# Customer Churn Prediction and Retention Insights

End-to-end ML project on the IBM **Telco Customer Churn** dataset (7,043 customers, ~26.5% churn):
EDA → preprocessing → model comparison with class-imbalance handling → SHAP explainability →
FastAPI serving → Streamlit front end → Docker.

## Results (5-fold stratified CV, tuned threshold)

| Model  |                       ROC-AUC | PR-AUC | Recall | Precision | F1 | Threshold |
|---|---|---|---|---|---|---|
| LogisticRegression (balanced) | **0.846** | 0.657 | 0.753 | 0.549 | 0.635 | 0.565 |
| XGBoost (scale_pos_weight) | 0.840 | 0.656 | 0.754 | 0.541 | 0.630 | 0.505 |
| RandomForest (balanced) | 0.821 | 0.607 | 0.751 | 0.515 | 0.611 | 0.275 |

- Baseline Logistic Regression at the default 0.5 threshold (no class weighting) reaches only
  **0.524 CV recall** on churners; class weighting + threshold tuning lifts recall to
  **0.753** while holding precision ≈ 0.55.
- Best model by CV ROC-AUC (**LogisticRegression**, 0.8455) is refit on the full training set and
  deployed; held-out test: ROC-AUC **0.842**, PR-AUC 0.633, recall 0.738, precision 0.531.
- A churner recall of ~0.75 means ~3 of every 4 at-risk customers are flagged for retention
  outreach (at the cost of ~45% false positives), a sensible trade-off when retention offers are
  cheap relative to losing a customer.

## Top churn drivers (mean |SHAP|, aggregated per feature)

1. **Tenure** — short tenure sharply increases churn risk (first 6 months are critical)
2. **Monthly charges** — higher bills increase risk
3. **Contract type** — month-to-month strongly increases risk; two-year strongly decreases it
4. **Internet service** — fiber-optic customers churn far more than DSL/no-internet
5. **Total charges** — proxy for account age/lifetime spend

Figures: `reports/figures/` — EDA overview, SHAP beeswarm, aggregated importance, dependence plot.
Machine-readable metrics: `reports/metrics.json`, `reports/shap_importance.csv`.

## Project structure

```
├── data/telco_churn.csv          # dataset
├── src/
│   ├── preprocess.py             # cleaning + ColumnTransformer (scaler + one-hot, unknown-safe)
│   ├── train.py                  # CV comparison, threshold tuning, model persistence
│   └── shap_analysis.py          # SHAP values + figures
├── app/
│   ├── api.py                    # FastAPI: /health, /predict, /predict_batch
│   └── streamlit_app.py          # UI + retention playbook
├── models/churn_pipeline.joblib  # deployed pipeline + threshold
├── reports/                      # metrics.json, figures, SHAP importance
├── Dockerfile                    # all-in-one image (API + Streamlit)
└── docker-compose.yml            # split api / frontend services
```

## Quick start

```bash
pip install -r requirements.txt

# 1. Train + evaluate + save model (writes models/ and reports/)
python src/train.py

# 2. SHAP explainability
python src/shap_analysis.py

# 3. Serve
uvicorn app.api:app --port 8000          # API docs at http://localhost:8000/docs
streamlit run app/streamlit_app.py      # UI at http://localhost:8501
```

### Docker

```bash
# All-in-one container (API on :8000, UI on :8501)
docker build -t churn .
docker run -p 8000:8000 -p 8501:8501 churn

# Or split services
docker compose up --build
```

## API usage

```bash
curl -X POST http://localhost:8000/predict -H "Content-Type: application/json" -d '{
  "tenure": 3, "MonthlyCharges": 95.0, "TotalCharges": 285.0,
  "gender": "Male", "SeniorCitizen": "0", "Partner": "No", "Dependents": "No",
  "PhoneService": "Yes", "MultipleLines": "No", "InternetService": "Fiber optic",
  "OnlineSecurity": "No", "OnlineBackup": "No", "DeviceProtection": "No",
  "TechSupport": "No", "StreamingTV": "Yes", "StreamingMovies": "Yes",
  "Contract": "Month-to-month", "PaperlessBilling": "Yes",
  "PaymentMethod": "Electronic check"
}'
# -> {"churn_probability":0.9096,"will_churn":true,...}
```

## Methodology notes

- **Missing values**: 11 rows have a blank `TotalCharges` exactly when `tenure == 0`
  (new customers, nothing billed yet) — imputed with 0.
- **Encoding**: one-hot for categoricals (`handle_unknown="ignore"` so the API survives
  unseen categories); standardisation for numeric features.
- **Class imbalance**: `class_weight="balanced"` / `balanced_subsample` / XGBoost
  `scale_pos_weight`; decision thresholds tuned on out-of-fold predictions to hit a
  target recall of 0.75 with maximum precision.
- **Leakage control**: all preprocessing lives inside a scikit-learn `Pipeline` fit on
  training folds only; final metrics reported on a 20% stratified hold-out never seen in CV.

## Retention strategy takeaways

- Prioritise **month-to-month customers in months 0–6** with proactive onboarding offers.
- Push **contract upgrades** (biggest single lever: 42.7% → 2.8% churn across contract types).
- For **fiber-optic** subscribers, bundle tech support / online security at a discount.
- Incentivise **automatic payments** and target **high monthly bills** with loyalty discounts.
