import streamlit as st
import plotly.graph_objects as go
import plotly.express as px
import pandas as pd
import numpy as np
from utils.data_utils import load_telco_data
from utils.ml_utils import get_churn_model, get_shap_values, predict_single_customer


def show():
    st.markdown("## 🔍 Churn Prediction")
    st.markdown("Identify customers most likely to churn — and understand exactly why.")

    tab1, tab2, tab3 = st.tabs(["📋 All Customers", "🔎 Customer Lookup", "📊 Model Insights"])

    with tab1:
        _all_customers_tab()
    with tab2:
        _customer_lookup_tab()
    with tab3:
        _model_insights_tab()


def _all_customers_tab():
    df = load_telco_data()
    model, encoders, scaler, features, metrics = get_churn_model()
    from utils.data_utils import preprocess
    X, y, _, _, _ = preprocess(df, fit=False, encoders=encoders, scaler=scaler)
    X = X[features]
    probs = model.predict_proba(X)[:, 1]

    result = df[["customerID", "Contract", "tenure", "MonthlyCharges", "InternetService", "Churn"]].copy()
    result["ChurnProbability"] = (probs * 100).round(1)
    result["Risk"] = pd.cut(probs, bins=[0, 0.3, 0.6, 1.0],
                             labels=["Low", "Medium", "High"])

    col1, col2, col3 = st.columns(3)
    risk_filter = col1.selectbox("Filter by Risk", ["All", "High", "Medium", "Low"])
    contract_filter = col2.selectbox("Contract Type", ["All"] + list(df["Contract"].unique()))
    min_prob = col3.slider("Min Churn Probability (%)", 0, 100, 0)

    filtered = result.copy()
    if risk_filter != "All":
        filtered = filtered[filtered["Risk"] == risk_filter]
    if contract_filter != "All":
        filtered = filtered[filtered["Contract"] == contract_filter]
    filtered = filtered[filtered["ChurnProbability"] >= min_prob]
    filtered = filtered.sort_values("ChurnProbability", ascending=False)

    st.markdown(f"**Showing {len(filtered):,} customers**")

    def color_risk(val):
        if val == "High":
            return "background-color: red; color: white"
        elif val == "Medium":
            return "background-color: orange"
        elif val == "Low":
            return "background-color: green"
        return ""

    styled = filtered.head(200).style.map(color_risk, subset=["Risk"])
    st.dataframe(styled, use_container_width=True, height=420)

    
    csv = filtered.to_csv(index=False).encode("utf-8")
    st.download_button("⬇ Download Results CSV", csv, "churn_predictions.csv", "text/csv")


def _customer_lookup_tab():
    df = load_telco_data()
    st.markdown("### 🔎 Individual Customer Analysis")

    customer_id = st.text_input("Enter Customer ID", placeholder="e.g. C01000")

    if not customer_id:
        sample_ids = df["customerID"].sample(5, random_state=1).tolist()
        st.markdown(f"**Try one of these:** {', '.join(sample_ids)}")
        return

    result = predict_single_customer(customer_id)
    if result is None:
        st.error(f"Customer '{customer_id}' not found.")
        return

    prob = result["prob"]
    raw = result["raw"]
    shap_df = result["shap_df"].head(8)

    
    risk = "🔴 HIGH RISK" if prob > 0.6 else "🟡 MEDIUM RISK" if prob > 0.3 else "🟢 LOW RISK"
    risk_color = "#fef2f2" if prob > 0.6 else "#fffbeb" if prob > 0.3 else "#f0fdf4"

    st.markdown(f"""
    <div style="background:{risk_color}; border-radius:12px; padding:1.2rem; margin-bottom:1rem;">
        <h3 style="margin:0">{customer_id} &nbsp; {risk}</h3>
        <h2 style="margin:0.3rem 0 0">Churn Probability: {prob:.1%}</h2>
    </div>
    """, unsafe_allow_html=True)

    col1, col2 = st.columns(2)

    with col1:
        st.markdown("**Customer Profile**")
        profile_data = {
            "Contract": raw.get("Contract"),
            "Tenure": f"{raw.get('tenure')} months",
            "Monthly Charges": f"₹{raw.get('MonthlyCharges')}",
            "Internet": raw.get("InternetService"),
            "Tech Support": raw.get("TechSupport"),
            "Payment": raw.get("PaymentMethod"),
            "Senior Citizen": "Yes" if raw.get("SeniorCitizen") == 1 else "No",
        }
        for k, v in profile_data.items():
            st.markdown(f"- **{k}:** {v}")

    with col2:
        st.markdown("**Top Churn Risk Factors (SHAP)**")
        colors = ["#ef4444" if v > 0 else "#10b981" for v in shap_df["SHAP"]]
        fig = go.Figure(go.Bar(
            x=shap_df["SHAP"].values,
            y=shap_df["Feature"].values,
            orientation="h",
            marker_color=colors,
            text=[f"{v:+.3f}" for v in shap_df["SHAP"].values],
            textposition="outside"
        ))
        fig.update_layout(
            template="plotly_white", height=300,
            margin=dict(t=10, b=10, l=10, r=10),
            xaxis_title="SHAP Value (impact on churn probability)",
        )
        st.plotly_chart(fig, use_container_width=True)

    
    action, reason, color = _get_action(prob, raw)
    st.markdown(f"""
    <div style="background:{color}; border-radius:10px; padding:1rem; margin-top:1rem;">
        <strong>💡 Recommended Action:</strong> {action}<br>
        <small style="color:#6b7280">{reason}</small>
    </div>
    """, unsafe_allow_html=True)


def _get_action(prob, raw):
    if prob > 0.7:
        return (
            "🚨 Urgent Human Outreach",
            "Assign account manager. Offer personalised retention package.",
            "#fef2f2"
        )
    elif prob > 0.5:
        return (
            "💳 Offer Loyalty Discount (15–20%)",
            "Month-to-month risk. Incentivise annual contract upgrade.",
            "#fffbeb"
        )
    elif prob > 0.3:
        return (
            "📧 Proactive Check-In Email",
            "Mid-risk. Send satisfaction survey and highlight unused features.",
            "#eff6ff"
        )
    else:
        return (
            "✅ Maintain Engagement",
            "Low risk. Include in rewards/loyalty programme.",
            "#f0fdf4"
        )


def _model_insights_tab():
    model, _, _, features, metrics = get_churn_model()
    shap_vals, X_sample, feat_names = get_shap_values()

    col1, col2 = st.columns(2)

    with col1:
        st.markdown("#### ROC Curve")
        fig = go.Figure()
        fig.add_trace(go.Scatter(
            x=metrics["fpr"], y=metrics["tpr"],
            mode="lines", name=f"AUC = {metrics['auc']:.4f}",
            line=dict(color="#7c3aed", width=2.5)
        ))
        fig.add_trace(go.Scatter(x=[0,1], y=[0,1], mode="lines",
                                 line=dict(dash="dash", color="gray"), name="Random"))
        fig.update_layout(template="plotly_white", height=350,
                          xaxis_title="FPR", yaxis_title="TPR",
                          margin=dict(t=20, b=20))
        st.plotly_chart(fig, use_container_width=True)

    with col2:
        st.markdown("#### Confusion Matrix")
        cm = metrics["conf_matrix"]
        fig2 = px.imshow(cm, text_auto=True, color_continuous_scale="Blues",
                         labels=dict(x="Predicted", y="Actual"),
                         x=["Not Churn", "Churn"], y=["Not Churn", "Churn"])
        fig2.update_layout(height=350, margin=dict(t=20, b=20))
        st.plotly_chart(fig2, use_container_width=True)

    st.markdown("#### Feature Importance (Mean |SHAP|)")
    mean_shap = np.abs(shap_vals).mean(axis=0)
    fi_df = pd.DataFrame({"Feature": feat_names, "Importance": mean_shap})
    fi_df = fi_df.sort_values("Importance", ascending=True).tail(15)
    fig3 = px.bar(fi_df, x="Importance", y="Feature", orientation="h",
                  color="Importance", color_continuous_scale="Purples",
                  template="plotly_white")
    fig3.update_layout(height=450, margin=dict(t=10, b=10), showlegend=False)
    st.plotly_chart(fig3, use_container_width=True)
