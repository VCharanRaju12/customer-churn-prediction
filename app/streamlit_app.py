"""Streamlit front end for the churn prediction API.

Run:  streamlit run app/streamlit_app.py
Set API_URL to point at the FastAPI service (default http://localhost:8000).
"""
import json
import os

import pandas as pd
import requests
import streamlit as st

API_URL = os.getenv("API_URL", "http://localhost:8000")

st.set_page_config(page_title="Telco Churn Predictor", page_icon="📉", layout="wide")
st.title("📉 Customer Churn Prediction & Retention Insights")

try:
    meta = requests.get(f"{API_URL}/health", timeout=5).json()
    st.caption(f"Model: **{meta['model']}**  |  decision threshold: **{meta['threshold']}**")
except requests.exceptions.RequestException:
    st.error(f"Cannot reach the API at {API_URL}. Start it with: "
             "`uvicorn app.api:app --port 8000` (or set API_URL).")
    st.stop()

with st.sidebar:
    st.header("Customer profile")
    tenure = st.slider("Tenure (months)", 0, 72, 12)
    monthly = st.slider("Monthly charges ($)", 18.0, 120.0, 70.0, 0.5)
    total = st.number_input("Total charges ($)", 0.0, 9000.0, monthly * tenure)
    contract = st.selectbox("Contract", ["Month-to-month", "One year", "Two year"])
    internet = st.selectbox("Internet service", ["DSL", "Fiber optic", "No"])
    payment = st.selectbox("Payment method",
                           ["Electronic check", "Mailed check",
                            "Bank transfer (automatic)", "Credit card (automatic)"])
    gender = st.radio("Gender", ["Female", "Male"], horizontal=True)
    partner = st.toggle("Has partner", value=True)
    dependents = st.toggle("Has dependents")
    senior = st.toggle("Senior citizen")
    st.divider()
    phone = st.toggle("Phone service", value=True)
    multiple = st.selectbox("Multiple lines", ["No", "Yes", "No phone service"])
    st.divider()
    st.markdown("**Internet add-ons**")
    cols = st.columns(2)
    security = cols[0].toggle("Online security")
    backup = cols[1].toggle("Online backup")
    protection = cols[0].toggle("Device protection")
    techsupport = cols[1].toggle("Tech support")
    stv = cols[0].toggle("Streaming TV")
    smv = cols[1].toggle("Streaming movies")
    paperless = st.toggle("Paperless billing", value=True)

payload = {
    "tenure": tenure, "MonthlyCharges": monthly, "TotalCharges": total,
    "gender": gender, "SeniorCitizen": "1" if senior else "0",
    "Partner": "Yes" if partner else "No", "Dependents": "Yes" if dependents else "No",
    "PhoneService": "Yes" if phone else "No", "MultipleLines": multiple,
    "InternetService": internet, "OnlineSecurity": "Yes" if security else "No",
    "OnlineBackup": "Yes" if backup else "No",
    "DeviceProtection": "Yes" if protection else "No",
    "TechSupport": "Yes" if techsupport else "No",
    "StreamingTV": "Yes" if stv else "No", "StreamingMovies": "Yes" if smv else "No",
    "Contract": contract, "PaperlessBilling": "Yes" if paperless else "No",
    "PaymentMethod": payment,
}

left, right = st.columns([1, 2])

with left:
    if st.button("Predict churn risk", type="primary", use_container_width=True):
        r = requests.post(f"{API_URL}/predict", json=payload, timeout=10)
        r.raise_for_status()
        out = r.json()
        st.session_state["last"] = out
        st.metric("Churn probability", f"{out['churn_probability']:.1%}")
        if out["will_churn"]:
            st.error(f"⚠️ Likely to churn (≥ {out['threshold']})")
        else:
            st.success("✅ Likely to stay")
    if "last" in st.session_state:
        p = st.session_state["last"]["churn_probability"]
        st.progress(min(max(p, 0.0), 1.0), text=f"risk score {p:.2f}")

with right:
    st.subheader("Retention playbook")
    tips = []
    if contract == "Month-to-month":
        tips.append("📌 **Contract**: offer a 1-year upgrade incentive — month-to-month customers "
                    "churn ~40%, two-year customers ~3%.")
    if tenure <= 6:
        tips.append("📌 **Onboarding**: first-6-month customers are the highest-risk group — "
                    "schedule a proactive success call.")
    if internet == "Fiber optic":
        tips.append("📌 **Fiber optic**: highest churn among internet types — bundle with "
                    "TechSupport/OnlineSecurity discounts.")
    if not techsupport:
        tips.append("📌 **Tech support**: customers without support churn more — offer a free "
                    "support trial.")
    if monthly > 80:
        tips.append("📌 **Price**: monthly charges above ~$80 raise churn risk — consider a "
                    "loyalty discount or plan review.")
    if payment == "Electronic check":
        tips.append("📌 **Payments**: e-check users churn more than auto-pay users — nudge "
                    "toward automatic bank/credit-card payment.")
    if not tips:
        st.info("This profile looks healthy — no urgent retention action needed.")
    for t in tips:
        st.write(t)

with st.expander("Raw request / response"):
    st.code(json.dumps({"request": payload, "response": st.session_state.get("last")}, indent=2),
            language="json")
