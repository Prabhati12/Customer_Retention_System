import streamlit as st
import plotly.express as px
import plotly.graph_objects as go
import pandas as pd
import numpy as np
from utils.data_utils import load_telco_data
from utils.ml_utils import get_churn_model


def show():
    st.markdown('<div class="main-header">Customer Retention System</div>', unsafe_allow_html=True)
    st.markdown('<div class="sub-header"> — predict churn, segment customers, and drive retention decisions.</div>', unsafe_allow_html=True)

    df = load_telco_data()
    model, _, _, features, metrics = get_churn_model()

    churn_rate = (df["Churn"] == "Yes").mean()
    total = len(df)
    churned = (df["Churn"] == "Yes").sum()
    avg_revenue = df["MonthlyCharges"].mean()
    revenue_at_risk = df[df["Churn"] == "Yes"]["MonthlyCharges"].sum()

    
    col1, col2, col3, col4, col5 = st.columns(5)
    with col1:
        st.metric("Total Customers", f"{total:,}")
    with col2:
        st.metric("Churn Rate", f"{churn_rate:.1%}", delta=f"-{churn_rate:.1%} target", delta_color="inverse")
    with col3:
        st.metric("Churned", f"{churned:,}", delta="lost customers", delta_color="inverse")
    with col4:
        st.metric("Avg Monthly Revenue", f"₹{avg_revenue:.0f}")
    with col5:
        st.metric("Monthly Revenue at Risk", f"₹{revenue_at_risk:,.0f}", delta="from churners", delta_color="inverse")

    st.divider()

    col1, col2 = st.columns(2)

    with col1:
        st.markdown("#### Churn by Contract Type")
        ct = df.groupby(["Contract", "Churn"]).size().reset_index(name="Count")
        fig = px.bar(ct, x="Contract", y="Count", color="Churn",
                     color_discrete_map={"Yes": "#ef4444", "No": "#10b981"},
                     barmode="group", template="plotly_white")
        fig.update_layout(height=300, margin=dict(t=10, b=10))
        st.plotly_chart(fig, use_container_width=True)

    with col2:
        st.markdown("#### Monthly Charges Distribution")
        fig = px.histogram(df, x="MonthlyCharges", color="Churn",
                           color_discrete_map={"Yes": "#ef4444", "No": "#10b981"},
                           nbins=40, opacity=0.75, barmode="overlay",
                           template="plotly_white")
        fig.update_layout(height=300, margin=dict(t=10, b=10))
        st.plotly_chart(fig, use_container_width=True)

    col1, col2 = st.columns(2)

    with col1:
        st.markdown("#### Churn by Internet Service")
        ct2 = df.groupby(["InternetService", "Churn"]).size().reset_index(name="Count")
        ct2["Rate"] = ct2.groupby("InternetService")["Count"].transform(lambda x: x / x.sum())
        fig2 = px.bar(ct2[ct2["Churn"] == "Yes"], x="InternetService", y="Rate",
                      color="Rate", color_continuous_scale="Reds",
                      template="plotly_white", labels={"Rate": "Churn Rate"})
        fig2.update_layout(height=300, margin=dict(t=10, b=10), showlegend=False)
        fig2.update_traces(text=ct2[ct2["Churn"] == "Yes"]["Rate"].apply(lambda x: f"{x:.0%}"),
                           textposition="outside")
        st.plotly_chart(fig2, use_container_width=True)

    with col2:
        st.markdown("#### Tenure vs Churn Risk")
        bins = pd.cut(df["tenure"], bins=[0, 12, 24, 48, 72], labels=["0–12m", "12–24m", "24–48m", "48–72m"])
        ct3 = df.groupby(bins)["Churn"].apply(lambda x: (x == "Yes").mean()).reset_index()
        ct3.columns = ["Tenure", "ChurnRate"]
        fig3 = px.bar(ct3, x="Tenure", y="ChurnRate",
                      color="ChurnRate", color_continuous_scale="RdYlGn_r",
                      template="plotly_white", labels={"ChurnRate": "Churn Rate"})
        fig3.update_layout(height=300, margin=dict(t=10, b=10), showlegend=False)
        fig3.update_yaxes(tickformat=".0%")
        st.plotly_chart(fig3, use_container_width=True)

    st.divider()
    st.markdown("#### Model Performance Summary")
    c1, c2, c3, c4 = st.columns(4)
    rep = metrics["report"]
    c1.metric("ROC-AUC", f"{metrics['auc']:.4f}")
    c2.metric("Precision (Churn)", f"{rep['1']['precision']:.3f}")
    c3.metric("Recall (Churn)", f"{rep['1']['recall']:.3f}")
    c4.metric("F1 Score (Churn)", f"{rep['1']['f1-score']:.3f}")
