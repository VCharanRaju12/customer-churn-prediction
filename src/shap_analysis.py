"""SHAP explainability for the deployed churn model.

Usage: python3 src/shap_analysis.py
Outputs: reports/figures/shap_*.png, reports/shap_importance.csv
"""
import sys
from pathlib import Path

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import shap
from sklearn.model_selection import train_test_split

sys.path.insert(0, str(Path(__file__).parent))
from preprocess import NUMERIC_FEATURES, TARGET, build_preprocessor, load_data

ROOT = Path(__file__).resolve().parents[1]
FIGS = ROOT / "reports" / "figures"


def original_feature(name: str) -> str:
    """Map transformed column name (num__x / cat__x_value) back to its source feature."""
    name = name.split("__", 1)[-1]  # strip num__ / cat__ prefix
    if name in NUMERIC_FEATURES:
        return name
    for f in ["MultipleLines", "InternetService", "OnlineSecurity", "OnlineBackup",
              "DeviceProtection", "TechSupport", "StreamingTV", "StreamingMovies",
              "PaymentMethod", "Contract", "gender", "Partner", "Dependents",
              "PhoneService", "PaperlessBilling", "SeniorCitizen"]:
        if name.startswith(f + "_"):
            return f
    return name


def main():
    bundle = joblib.load(ROOT / "models" / "churn_pipeline.joblib")
    pipe, threshold = bundle["pipeline"], bundle["threshold"]

    df = load_data(ROOT / "data" / "telco_churn.csv")
    X = df.drop(columns=[TARGET])
    _, X_te = train_test_split(X, test_size=0.2,
                               stratify=df[TARGET], random_state=42)
    X_te = X_te.sample(500, random_state=42)

    Xt = pipe.named_steps["prep"].transform(X_te)
    model = pipe.named_steps["model"]
    names = pipe.named_steps["prep"].get_feature_names_out()

    explainer = shap.LinearExplainer(model, Xt)  # exact SHAP for linear models
    sv = explainer.shap_values(Xt)
    if isinstance(sv, list):
        sv = sv[1]

    # --- Beeswarm summary plot (transformed feature space) ---
    plt.figure(figsize=(9, 7))
    shap.summary_plot(sv, Xt, feature_names=names, max_display=15, show=False)
    plt.tight_layout()
    plt.savefig(FIGS / "shap_summary.png", dpi=130, bbox_inches="tight")
    plt.close()

    # --- Aggregate to original features for business-readable ranking ---
    agg = pd.DataFrame(sv, columns=names)
    agg.columns = [original_feature(c) for c in agg.columns]
    agg = agg.T.groupby(level=0).sum().T  # sum one-hot contributions per source feature
    mean_abs = agg.abs().mean().sort_values(ascending=False)

    imp = mean_abs.rename("mean_abs_shap").to_frame()
    imp["direction"] = np.where(agg.mean() >= 0, "increases churn risk", "decreases churn risk")
    imp.to_csv(ROOT / "reports" / "shap_importance.csv")
    print(imp.head(10))

    plt.figure(figsize=(9, 5.5))
    mean_abs.sort_values().plot.barh(color="#3B6FD4")
    plt.xlabel("Mean |SHAP| (aggregated per feature)")
    plt.title("Churn drivers — mean |SHAP| by original feature")
    plt.tight_layout()
    plt.savefig(FIGS / "shap_importance.png", dpi=130)
    plt.close()

    # --- Dependence plot for the top driver ---
    top = mean_abs.index[0]
    top_cols = [c for c in names if original_feature(c) == top]
    j = [list(names).index(c) for c in top_cols]
    contrib = sv[:, j].sum(axis=1)
    if top in NUMERIC_FEATURES:
        xvals = X_te[top].values
    else:  # show months for contract types via categorical code of top dummy
        xvals = np.array([list(names).index(top_cols[0])] * len(X_te))  # placeholder
        xvals = X_te[top].astype("category").cat.codes.values

    plt.figure(figsize=(7, 5))
    sc = plt.scatter(xvals, contrib, c=X_te["MonthlyCharges"], cmap="coolwarm", s=14, alpha=.7)
    plt.colorbar(sc, label="MonthlyCharges")
    plt.xlabel(top); plt.ylabel(f"SHAP contribution ({top})")
    plt.title(f"Dependence plot: {top}")
    plt.tight_layout()
    plt.savefig(FIGS / "shap_dependence.png", dpi=130)
    plt.close()

    print(f"\nThreshold used at inference: {threshold}")
    print("Figures saved to reports/figures/shap_*.png")


if __name__ == "__main__":
    main()
