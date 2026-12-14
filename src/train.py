"""Train and compare churn models with stratified CV, class weighting and threshold tuning.

Usage: python3 src/train.py
Outputs: models/churn_pipeline.joblib, reports/metrics.json, reports/figures/*.png
"""
import json
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (average_precision_score, f1_score,
                             precision_score, recall_score, roc_auc_score)
from sklearn.model_selection import StratifiedKFold, cross_val_predict, train_test_split
from xgboost import XGBClassifier

sys.path.insert(0, str(Path(__file__).parent))
from preprocess import TARGET, build_preprocessor, load_data

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "telco_churn.csv"
MODELS = ROOT / "models"
REPORTS = ROOT / "reports"
FIGS = REPORTS / "figures"

RANDOM_STATE = 42
POS_WEIGHT = 5174 / 1869  # scale_pos_weight for XGBoost


def get_models():
    """Class-imbalance-aware model zoo."""
    return {
        "LogisticRegression": LogisticRegression(
            max_iter=2000, class_weight="balanced", random_state=RANDOM_STATE
        ),
        "RandomForest": RandomForestClassifier(
            n_estimators=300, class_weight="balanced_subsample",
            random_state=RANDOM_STATE, n_jobs=-1,
        ),
        "XGBoost": XGBClassifier(
            n_estimators=300, learning_rate=0.08, max_depth=4,
            subsample=0.9, colsample_bytree=0.8,
            scale_pos_weight=POS_WEIGHT,
            eval_metric="auc", random_state=RANDOM_STATE, n_jobs=-1,
        ),
    }


def tune_threshold(y_true, y_prob, target_recall=0.75):
    """Pick the lowest threshold that reaches the target recall on churners."""
    best_t, best_prec = 0.5, 0.0
    for t in np.linspace(0.05, 0.9, 171):
        pred = (y_prob >= t).astype(int)
        rec = recall_score(y_true, pred, zero_division=0)
        if rec >= target_recall:
            p = precision_score(y_true, pred, zero_division=0)
            if p > best_prec:
                best_t, best_prec = t, p
    return float(best_t)


def evaluate_cv(name, model, X_tr, y_tr, prep):
    """Out-of-fold CV metrics with a tuned decision threshold."""
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
    pipe = _make_pipe(prep, model)
    y_prob = cross_val_predict(pipe, X_tr, y_tr, cv=skf, method="predict_proba")[:, 1]
    t = tune_threshold(y_tr, y_prob)
    y_pred = (y_prob >= t).astype(int)
    return {
        "model": name,
        "cv_roc_auc": round(roc_auc_score(y_tr, y_prob), 4),
        "cv_pr_auc": round(average_precision_score(y_tr, y_prob), 4),
        "threshold": round(t, 3),
        "cv_recall": round(recall_score(y_tr, y_pred), 4),
        "cv_precision": round(precision_score(y_tr, y_pred), 4),
        "cv_f1": round(f1_score(y_tr, y_pred), 4),
        "y_prob": y_prob,
    }, pipe


def _make_pipe(prep, model):
    from sklearn.pipeline import Pipeline
    return Pipeline([("prep", prep), ("model", model)])


def main():
    MODELS.mkdir(exist_ok=True)
    df = load_data(DATA)
    X = df.drop(columns=[TARGET])
    y = df[TARGET].map({"Yes": 1, "No": 0})

    X_tr, X_te, y_tr, y_te = train_test_split(
        X, y, test_size=0.2, stratify=y, random_state=RANDOM_STATE
    )

    results = {}
    for name, model in get_models().items():
        metrics, _ = evaluate_cv(name, model, X_tr, y_tr, build_preprocessor())
        print(json.dumps({k: v for k, v in metrics.items() if k != "y_prob"}, indent=2))
        results[name] = metrics

    best_name = max(results, key=lambda k: results[k]["cv_roc_auc"])
    best = results[best_name]
    print(f"\nBest model (CV ROC-AUC): {best_name}")

    # Refit best model on full training set, evaluate once on held-out test set
    pipe = _make_pipe(build_preprocessor(), get_models()[best_name])
    pipe.fit(X_tr, y_tr)
    y_prob_te = pipe.predict_proba(X_te)[:, 1]
    y_pred_te = (y_prob_te >= best["threshold"]).astype(int)
    test_metrics = {
        "test_roc_auc": round(roc_auc_score(y_te, y_prob_te), 4),
        "test_pr_auc": round(average_precision_score(y_te, y_prob_te), 4),
        "test_recall": round(recall_score(y_te, y_pred_te), 4),
        "test_precision": round(precision_score(y_te, y_pred_te), 4),
        "test_f1": round(f1_score(y_te, y_pred_te), 4),
    }
    print(json.dumps(test_metrics, indent=2))

    # Logistic Regression at default 0.5 threshold = "before" class-imbalance handling
    base_pipe = _make_pipe(build_preprocessor(), LogisticRegression(
        max_iter=2000, random_state=RANDOM_STATE))
    base_prob = cross_val_predict(base_pipe, X_tr, y_tr,
                                  cv=StratifiedKFold(5, shuffle=True, random_state=RANDOM_STATE),
                                  method="predict_proba")[:, 1]
    baseline_recall = round(recall_score(y_tr, (base_prob >= 0.5).astype(int)), 4)

    joblib.dump({"pipeline": pipe, "threshold": best["threshold"],
                 "model_name": best_name}, MODELS / "churn_pipeline.joblib")

    (REPORTS / "metrics.json").write_text(json.dumps({
        "best_model": best_name,
        "threshold": best["threshold"],
        "cv": {k: v for k, v in best.items() if k not in ("model", "y_prob")},
        "test": test_metrics,
        "baseline_lr_recall_at_0.5": baseline_recall,
        "all_cv": {k: {kk: vv for kk, vv in v.items() if kk != "y_prob"}
                   for k, v in results.items()},
    }, indent=2))
    print("\nSaved models/churn_pipeline.joblib and reports/metrics.json")


if __name__ == "__main__":
    main()
