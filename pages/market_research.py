import streamlit as st
import plotly.express as px
import plotly.graph_objects as go
import pandas as pd
import numpy as np
from utils.data_utils import load_telco_data


def show():
    st.markdown("## 📈 Market Research & EDA")
    st.markdown("Deep-dive analytics on customer behaviour, revenue drivers, and churn patterns.")

    df = load_telco_data()
    df["TotalCharges"] = pd.to_numeric(df["TotalCharges"], errors="coerce").fillna(0)

    tab1, tab2, tab3 = st.tabs(["📊 Demographics", "💸 Revenue Analysis", "🔗 Correlation Heatmap"])

    with tab1:
        _demographics(df)
    with tab2:
        _revenue(df)
    with tab3:
        _correlation(df)


def _demographics(df):
    col1, col2 = st.columns(2)

    with col1:
        st.markdown("#### Gender vs Churn")
        ct = df.groupby(["gender", "Churn"]).size().reset_index(name="Count")
        fig = px.bar(ct, x="gender", y="Count", color="Churn",
                     color_discrete_map={"Yes": "#ef4444", "No": "#10b981"},
                     barmode="group", template="plotly_white")
        fig.update_layout(height=300, margin=dict(t=10, b=10))
        st.plotly_chart(fig, use_container_width=True)

    with col2:
        st.markdown("#### Senior Citizens vs Churn")
        df["SeniorLabel"] = df["SeniorCitizen"].map({0: "Non-Senior", 1: "Senior"})
        ct2 = df.groupby(["SeniorLabel", "Churn"]).size().reset_index(name="Count")
        fig2 = px.pie(ct2[ct2["Churn"] == "Yes"], values="Count", names="SeniorLabel",
                      hole=0.5, template="plotly_white",
                      color_discrete_sequence=["#7c3aed", "#c4b5fd"])
        fig2.update_layout(height=300, margin=dict(t=10, b=10))
        st.plotly_chart(fig2, use_container_width=True)

    col3, col4 = st.columns(2)

    with col3:
        st.markdown("#### Partner & Dependents")
        rows = []
        for col in ["Partner", "Dependents"]:
            for val in ["Yes", "No"]:
                sub = df[df[col] == val]
                rows.append({
                    "Feature": col, "Value": val,
                    "ChurnRate": (sub["Churn"] == "Yes").mean()
                })
        demo_df = pd.DataFrame(rows)
        fig3 = px.bar(demo_df, x="Feature", y="ChurnRate", color="Value",
                      barmode="group", template="plotly_white",
                      color_discrete_sequence=["#ef4444", "#10b981"],
                      labels={"ChurnRate": "Churn Rate"})
        fig3.update_layout(height=300, margin=dict(t=10, b=10))
        fig3.update_yaxes(tickformat=".0%")
        st.plotly_chart(fig3, use_container_width=True)

    with col4:
        st.markdown("#### Payment Method Breakdown")
        pm = df["PaymentMethod"].value_counts().reset_index()
        pm.columns = ["PaymentMethod", "Count"]
        fig4 = px.bar(pm, x="Count", y="PaymentMethod", orientation="h",
                      color="Count", color_continuous_scale="Purples",
                      template="plotly_white")
        fig4.update_layout(height=300, margin=dict(t=10, b=10), showlegend=False)
        st.plotly_chart(fig4, use_container_width=True)


def _revenue(df):
    col1, col2 = st.columns(2)

    with col1:
        st.markdown("#### Total Charges vs Tenure (by Churn)")
        sample = df.sample(min(2000, len(df)), random_state=42)
        fig = px.scatter(sample, x="tenure", y="TotalCharges", color="Churn",
                         color_discrete_map={"Yes": "#ef4444", "No": "#10b981"},
                         opacity=0.5, template="plotly_white",
                         trendline="ols")
        fig.update_layout(height=350, margin=dict(t=10, b=10))
        st.plotly_chart(fig, use_container_width=True)

    with col2:
        st.markdown("#### Monthly Charges by Contract (Box)")
        fig2 = px.box(df, x="Contract", y="MonthlyCharges", color="Churn",
                      color_discrete_map={"Yes": "#ef4444", "No": "#10b981"},
                      template="plotly_white")
        fig2.update_layout(height=350, margin=dict(t=10, b=10))
        st.plotly_chart(fig2, use_container_width=True)

    st.markdown("#### Revenue Funnel — Monthly Revenue by Service Tier")
    internet_rev = df.groupby("InternetService")["MonthlyCharges"].agg(["sum", "mean", "count"]).reset_index()
    internet_rev.columns = ["InternetService", "TotalRevenue", "AvgMonthly", "Customers"]
    internet_rev["ChurnRate"] = df.groupby("InternetService")["Churn"].apply(
        lambda x: (x == "Yes").mean()).values

    fig3 = go.Figure()
    fig3.add_trace(go.Bar(name="Total Revenue", x=internet_rev["InternetService"],
                          y=internet_rev["TotalRevenue"],
                          marker_color=["#3b82f6", "#7c3aed", "#10b981"]))
    fig3.add_trace(go.Scatter(name="Churn Rate", x=internet_rev["InternetService"],
                               y=internet_rev["ChurnRate"],
                               yaxis="y2", mode="lines+markers",
                               line=dict(color="#ef4444", width=2.5),
                               marker=dict(size=8)))
    fig3.update_layout(
        template="plotly_white", height=350,
        yaxis2=dict(overlaying="y", side="right", tickformat=".0%", title="Churn Rate"),
        yaxis_title="Total Monthly Revenue (₹)",
        margin=dict(t=20, b=10)
    )
    st.plotly_chart(fig3, use_container_width=True)


def _correlation(df):
    st.markdown("#### Feature Correlation with Churn")

    num_df = df.copy()
    num_df["Churn_num"] = (num_df["Churn"] == "Yes").astype(int)
    num_df["TotalCharges"] = pd.to_numeric(num_df["TotalCharges"], errors="coerce").fillna(0)

    from sklearn.preprocessing import LabelEncoder
    for col in num_df.select_dtypes("object").columns:
        if col not in ["customerID"]:
            le = LabelEncoder()
            num_df[col] = le.fit_transform(num_df[col].astype(str))

    corr_cols = [c for c in num_df.columns if c not in ["customerID", "Churn_num", "SeniorLabel"]]
    corr = num_df[corr_cols + ["Churn_num"]].corr()["Churn_num"].drop("Churn_num").sort_values()

    colors = ["#ef4444" if v > 0 else "#10b981" for v in corr.values]
    fig = go.Figure(go.Bar(
        x=corr.values, y=corr.index, orientation="h",
        marker_color=colors,
        text=[f"{v:+.3f}" for v in corr.values], textposition="outside"
    ))
    fig.update_layout(
        template="plotly_white", height=500,
        xaxis_title="Pearson Correlation with Churn",
        margin=dict(t=20, b=10, l=10, r=60)
    )
    st.plotly_chart(fig, use_container_width=True)
    st.caption("Red = positive correlation with churn (risk factor). Green = negative (protective factor).")

    st.markdown("#### Full Correlation Matrix (Numeric Features)")
    num_only = num_df[["tenure", "MonthlyCharges", "TotalCharges", "SeniorCitizen", "Churn_num"]].corr()
    fig2 = px.imshow(num_only.round(3), text_auto=True,
                     color_continuous_scale="RdBu_r", zmin=-1, zmax=1,
                     template="plotly_white")
    fig2.update_layout(height=400, margin=dict(t=20, b=10))
    st.plotly_chart(fig2, use_container_width=True)
