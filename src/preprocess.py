"""Data loading and preprocessing utilities for the Telco churn project."""
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler

NUMERIC_FEATURES = ["tenure", "MonthlyCharges", "TotalCharges"]
CATEGORICAL_FEATURES = [
    "gender", "SeniorCitizen", "Partner", "Dependents", "PhoneService",
    "MultipleLines", "InternetService", "OnlineSecurity", "OnlineBackup",
    "DeviceProtection", "TechSupport", "StreamingTV", "StreamingMovies",
    "Contract", "PaperlessBilling", "PaymentMethod",
]
TARGET = "Churn"


def load_data(path: str) -> pd.DataFrame:
    """Load raw CSV, fix TotalCharges blanks (tenure==0 -> charge 0), drop customerID."""
    df = pd.read_csv(path)
    df["TotalCharges"] = df["TotalCharges"].replace(" ", np.nan).astype(float)
    df["TotalCharges"] = df["TotalCharges"].fillna(0.0)  # tenure 0 -> no charges yet
    df = df.drop(columns=["customerID"])
    return df


def build_preprocessor() -> ColumnTransformer:
    """Numeric scaling + one-hot encoding of categoricals (unknown-safe for serving)."""
    return ColumnTransformer(
        transformers=[
            ("num", StandardScaler(), NUMERIC_FEATURES),
            ("cat", OneHotEncoder(handle_unknown="ignore"), CATEGORICAL_FEATURES),
        ]
    )


def clean_input(df: pd.DataFrame) -> pd.DataFrame:
    """Coerce raw API input into model-ready raw feature frame."""
    df = df.copy()
    for c in NUMERIC_FEATURES:
        df[c] = pd.to_numeric(df[c], errors="coerce")
    return df[NUMERIC_FEATURES + CATEGORICAL_FEATURES]
