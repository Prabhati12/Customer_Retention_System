import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
from utils.ml_utils import get_churn_model
from utils.data_utils import preprocess


REQUIRED_COLS = [
    "customerID", "gender", "SeniorCitizen", "Partner", "Dependents",
    "tenure", "PhoneService", "MultipleLines", "InternetService",
    "OnlineSecurity", "TechSupport", "StreamingTV", "Contract",
    "PaperlessBilling", "PaymentMethod", "MonthlyCharges", "TotalCharges"
]


def show():
    st.markdown("## 📤 Upload Your Own Data")
    st.markdown("Upload a CSV with the same schema as the Telco Churn dataset to run predictions on your customers.")

    st.info(f"**Required columns:** {', '.join(REQUIRED_COLS)}", icon="ℹ️")


    template = pd.DataFrame(columns=REQUIRED_COLS + ["Churn"])
    template.loc[0] = [
        "C99999", "Female", 0, "Yes", "No", 24, "Yes", "No", "Fiber optic",
        "No", "No", "Yes", "Month-to-month", "Yes", "Electronic check",
        75.50, 1812.0, "Yes"
    ]
    csv_template = template.to_csv(index=False).encode("utf-8")
    st.download_button("⬇ Download Template CSV", csv_template, "template.csv", "text/csv")

    uploaded = st.file_uploader("Upload your CSV", type=["csv"])

    if uploaded is None:
        st.markdown("---")
        st.markdown("### How it works")
        st.markdown("""
        1. Download the template above
        2. Fill it with your customer data (or use the same column names as IBM Telco Churn dataset)
        3. Upload the file — predictions run instantly
        4. Download results with churn probabilities and recommended actions
        """)
        return

    try:
        df = pd.read_csv(uploaded)
        st.success(f"✅ Loaded {len(df):,} customers from uploaded file.")
    except Exception as e:
        st.error(f"Could not read file: {e}")
        return

    missing = [c for c in REQUIRED_COLS if c not in df.columns]
    if missing:
        st.error(f"Missing columns: {missing}")
        return

    model, encoders, scaler, features, _ = get_churn_model()

    try:
        X, _, _, _, _ = preprocess(df, fit=False, encoders=encoders, scaler=scaler)
        X = X[features]
        probs = model.predict_proba(X)[:, 1]
    except Exception as e:
        st.error(f"Prediction failed: {e}. Check that your data matches the expected schema.")
        return

    result = df[["customerID", "Contract", "tenure", "MonthlyCharges"]].copy()
    result["ChurnProbability"] = (probs * 100).round(1)
    result["Risk"] = pd.cut(probs, bins=[0, 0.3, 0.6, 1.0], labels=["Low", "Medium", "High"])
    result["RecommendedAction"] = result["ChurnProbability"].apply(_assign_action)
    result = result.sort_values("ChurnProbability", ascending=False)

    col1, col2, col3 = st.columns(3)
    col1.metric("Total Uploaded", len(result))
    col2.metric("High Risk", (result["Risk"] == "High").sum())
    col3.metric("Avg Churn Prob", f"{probs.mean():.1%}")

    st.markdown("#### Prediction Results")
    st.dataframe(result, use_container_width=True, height=400)


    risk_counts = result["Risk"].value_counts().reset_index()
    risk_counts.columns = ["Risk", "Count"]
    fig = px.pie(risk_counts, names="Risk", values="Count",
                 color="Risk", hole=0.5, template="plotly_white",
                 color_discrete_map={"High": "#ef4444", "Medium": "#f59e0b", "Low": "#10b981"})
    fig.update_layout(height=300, margin=dict(t=20, b=10))
    st.plotly_chart(fig, use_container_width=True)

    csv = result.to_csv(index=False).encode("utf-8")
    st.download_button("⬇ Download Predictions CSV", csv, "custom_predictions.csv", "text/csv")


def _assign_action(prob):
    if prob >= 70:
        return "🚨 Urgent Outreach"
    elif prob >= 50:
        return "💳 Loyalty Discount"
    elif prob >= 30:
        return "📧 Email Campaign"
    else:
        return "✅ Loyalty Rewards"
