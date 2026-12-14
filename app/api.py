"""FastAPI churn prediction service.

Run:  uvicorn app.api:app --host 0.0.0.0 --port 8000
Docs: http://localhost:8000/docs
"""
import sys
from pathlib import Path

import joblib
import pandas as pd
from fastapi import FastAPI
from pydantic import BaseModel, Field

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from preprocess import CATEGORICAL_FEATURES, NUMERIC_FEATURES, clean_input  # noqa: E402

app = FastAPI(title="Telco Churn Prediction API", version="1.0.0")
bundle = joblib.load(ROOT / "models" / "churn_pipeline.joblib")
PIPELINE, THRESHOLD, MODEL_NAME = bundle["pipeline"], bundle["threshold"], bundle["model_name"]

CAT_DEFAULTS = {f: "No" for f in CATEGORICAL_FEATURES}
CAT_DEFAULTS.update({"gender": "Female", "Contract": "Month-to-month",
                     "InternetService": "DSL", "PaymentMethod": "Electronic check",
                     "MultipleLines": "No phone service"})

CustomerIn = type("CustomerIn", (BaseModel,), {
    "__annotations__": {
        **{f: float for f in NUMERIC_FEATURES},
        **{f: str for f in CATEGORICAL_FEATURES},
    },
    "__doc__": "Single customer record. All 19 features; sensible defaults for optional fields.",
})


class PredictionOut(BaseModel):
    churn_probability: float = Field(..., ge=0, le=1)
    will_churn: bool
    threshold: float
    model: str


def _predict(df: pd.DataFrame):
    df = clean_input(df)
    prob = PIPELINE.predict_proba(df)[:, 1]
    return prob


@app.get("/health")
def health():
    return {"status": "ok", "model": MODEL_NAME, "threshold": THRESHOLD}


@app.post("/predict", response_model=PredictionOut)
def predict(customer: CustomerIn):
    row = customer.model_dump()
    prob = _predict(pd.DataFrame([row]))[0]
    return PredictionOut(churn_probability=round(float(prob), 4),
                         will_churn=bool(prob >= THRESHOLD),
                         threshold=THRESHOLD, model=MODEL_NAME)


@app.post("/predict_batch")
def predict_batch(customers: list[CustomerIn]):
    if not customers:
        return {"predictions": []}
    df = pd.DataFrame([c.model_dump() for c in customers])
    probs = _predict(df)
    return {"predictions": [
        {"index": i, "churn_probability": round(float(p), 4), "will_churn": bool(p >= THRESHOLD)}
        for i, p in enumerate(probs)
    ]}
