import pandas as pd
import numpy as np
from sklearn.preprocessing import LabelEncoder, StandardScaler
import streamlit as st
import os


@st.cache_data
def load_telco_data():
    """Load and return cleaned Telco dataset (generated if not present)."""
    try:
        df = pd.read_csv("data/telco_churn.csv")
    except FileNotFoundError:
        df = generate_synthetic_telco()
        os.makedirs("data", exist_ok=True)
        df.to_csv("data/telco_churn.csv", index=False)
    return df


def generate_synthetic_telco(n=7043, seed=42):
    """Generate a realistic synthetic Telco-like churn dataset."""
    rng = np.random.default_rng(seed)

    tenure = rng.integers(0, 72, n)
    monthly_charges = rng.uniform(18, 118, n).round(2)
    total_charges = (tenure * monthly_charges * rng.uniform(0.9, 1.1, n)).round(2)

    contract = rng.choice(["Month-to-month", "One year", "Two year"],
                          n, p=[0.55, 0.24, 0.21])
    internet = rng.choice(["DSL", "Fiber optic", "No"], n, p=[0.34, 0.44, 0.22])
    payment = rng.choice(
        ["Electronic check", "Mailed check", "Bank transfer (automatic)", "Credit card (automatic)"],
        n, p=[0.34, 0.23, 0.22, 0.21]
    )
    senior = rng.choice([0, 1], n, p=[0.84, 0.16])
    partner = rng.choice(["Yes", "No"], n, p=[0.48, 0.52])
    dependents = rng.choice(["Yes", "No"], n, p=[0.30, 0.70])
    phone = rng.choice(["Yes", "No"], n, p=[0.90, 0.10])
    multi_lines = np.where(phone == "Yes",
                           rng.choice(["Yes", "No"], n), "No phone service")
    online_sec = np.where(internet != "No",
                          rng.choice(["Yes", "No"], n), "No internet service")
    tech_support = np.where(internet != "No",
                            rng.choice(["Yes", "No"], n), "No internet service")
    streaming = np.where(internet != "No",
                         rng.choice(["Yes", "No"], n), "No internet service")
    paperless = rng.choice(["Yes", "No"], n, p=[0.59, 0.41])

    
    churn_prob = (
        0.05
        + 0.30 * (contract == "Month-to-month").astype(float)
        + 0.15 * (internet == "Fiber optic").astype(float)
        + 0.10 * (payment == "Electronic check").astype(float)
        + 0.10 * (online_sec == "No").astype(float)
        + 0.05 * senior
        - 0.20 * (tenure > 36).astype(float)
        - 0.10 * (contract == "Two year").astype(float)
        + rng.normal(0, 0.05, n)
    ).clip(0, 1)

    churn = (rng.uniform(0, 1, n) < churn_prob).astype(str)
    churn = np.where(churn == "True", "Yes", "No")

    customer_ids = [f"C{str(i+1000).zfill(5)}" for i in range(n)]

    df = pd.DataFrame({
        "customerID": customer_ids,
        "gender": rng.choice(["Male", "Female"], n),
        "SeniorCitizen": senior,
        "Partner": partner,
        "Dependents": dependents,
        "tenure": tenure,
        "PhoneService": phone,
        "MultipleLines": multi_lines,
        "InternetService": internet,
        "OnlineSecurity": online_sec,
        "TechSupport": tech_support,
        "StreamingTV": streaming,
        "Contract": contract,
        "PaperlessBilling": paperless,
        "PaymentMethod": payment,
        "MonthlyCharges": monthly_charges,
        "TotalCharges": total_charges,
        "Churn": churn,
    })
    return df


def preprocess(df, fit=True, encoders=None, scaler=None):
    """Encode categoricals and scale numerics. Returns X, y, encoders, scaler."""
    df = df.copy()
    if "TotalCharges" in df.columns:
        df["TotalCharges"] = pd.to_numeric(df["TotalCharges"], errors="coerce").fillna(0)

    cat_cols = [c for c in df.select_dtypes("object").columns
                if c not in ["customerID", "Churn"]]
    num_cols = ["tenure", "MonthlyCharges", "TotalCharges"]

    if fit:
        encoders = {}
        for col in cat_cols:
            le = LabelEncoder()
            df[col] = le.fit_transform(df[col].astype(str))
            encoders[col] = le
        scaler = StandardScaler()
        df[num_cols] = scaler.fit_transform(df[num_cols])
    else:
        for col in cat_cols:
            le = encoders[col]
            df[col] = df[col].astype(str).map(
                lambda x, le=le: le.transform([x])[0] if x in le.classes_ else 0
            )
        df[num_cols] = scaler.transform(df[num_cols])

    feature_cols = cat_cols + num_cols
    X = df[feature_cols]
    y = df["Churn"].map({"Yes": 1, "No": 0}) if "Churn" in df.columns else None
    return X, y, encoders, scaler, feature_cols


def get_rfm(df):
    """Compute RFM-like features from Telco data."""
    rfm = pd.DataFrame()
    rfm["CustomerID"] = df["customerID"]
    rfm["Recency"] = df["tenure"].max() - df["tenure"]   
    rfm["Frequency"] = df["tenure"]                       
    rfm["Monetary"] = df["TotalCharges"]
    rfm["MonthlyCharges"] = df["MonthlyCharges"]
    rfm["Contract"] = df["Contract"]
    rfm["Churn"] = df["Churn"]
    return rfm
