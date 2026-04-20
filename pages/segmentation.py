import streamlit as st
import plotly.express as px
import plotly.graph_objects as go
import pandas as pd
import numpy as np
from utils.ml_utils import get_segmentation_model


SEGMENT_COLORS = {
    "Champions":  "#10b981",
    "Loyal":      "#3b82f6",
    "At-Risk":    "#f59e0b",
    "Lost":       "#ef4444",
}

SEGMENT_DESC = {
    "Champions":  "High spend, long tenure, loyal. Protect and reward them.",
    "Loyal":      "Consistent, moderate risk. Upsell and deepen engagement.",
    "At-Risk":    "Showing early churn signals. Intervene proactively.",
    "Lost":       "High churn probability, low engagement. Urgent retention needed.",
}


def show():
    st.markdown("## 👥 Customer Segmentation")
    st.markdown("K-Means clustering on RFM features reveals 4 distinct customer groups.")

    km, pca, sc, rfm = get_segmentation_model()

    seg_counts = rfm["SegmentLabel"].value_counts().reset_index()
    seg_counts.columns = ["Segment", "Count"]

    
    cols = st.columns(4)
    for i, seg in enumerate(["Champions", "Loyal", "At-Risk", "Lost"]):
        count = rfm[rfm["SegmentLabel"] == seg].shape[0]
        pct = count / len(rfm) * 100
        churn_r = (rfm[rfm["SegmentLabel"] == seg]["Churn"] == "Yes").mean()
        with cols[i]:
            color = SEGMENT_COLORS[seg]
            st.markdown(f"""
            <div style="border-left:4px solid {color}; padding:0.8rem 1rem;
                        background:#f9fafb; border-radius:0 10px 10px 0; margin-bottom:0.5rem">
                <strong style="color:{color}">{seg}</strong><br>
                <span style="font-size:1.5rem; font-weight:700">{count:,}</span>
                <span style="color:#6b7280; font-size:0.85rem"> ({pct:.0f}%)</span><br>
                <small style="color:#6b7280">Churn rate: {churn_r:.0%}</small>
            </div>
            """, unsafe_allow_html=True)

    st.divider()
    tab1, tab2, tab3 = st.tabs(["🗺 Cluster Map", "📊 Segment Profiles", "📋 Customer List"])

    with tab1:
        _cluster_map(rfm)
    with tab2:
        _segment_profiles(rfm)
    with tab3:
        _customer_list(rfm)


def _cluster_map(rfm):
    st.markdown("#### PCA Cluster Visualisation (2D projection of RFM space)")

    sample = rfm.sample(min(2000, len(rfm)), random_state=42)

    fig = px.scatter(
        sample, x="PCA1", y="PCA2",
        color="SegmentLabel",
        color_discrete_map=SEGMENT_COLORS,
        hover_data=["CustomerID", "Monetary", "Frequency"],
        opacity=0.65,
        template="plotly_white",
        labels={"PCA1": "Principal Component 1", "PCA2": "Principal Component 2"},
        size_max=8,
    )
    fig.update_traces(marker=dict(size=5))
    fig.update_layout(height=480, margin=dict(t=20, b=20),
                      legend_title_text="Segment")
    st.plotly_chart(fig, use_container_width=True)
    st.caption("Each dot = one customer. Axes are PCA-reduced RFM dimensions (Recency, Frequency, Monetary, Monthly Charges).")


def _segment_profiles(rfm):
    st.markdown("#### Segment Statistics")

    profile = rfm.groupby("SegmentLabel").agg(
        Customers=("CustomerID", "count"),
        Avg_Tenure=("Frequency", "mean"),
        Avg_Revenue=("Monetary", "mean"),
        Avg_Monthly=("MonthlyCharges", "mean"),
        Churn_Rate=("Churn", lambda x: (x == "Yes").mean()),
    ).reset_index().round(2)
    profile["Churn_Rate"] = profile["Churn_Rate"].apply(lambda x: f"{x:.0%}")
    st.dataframe(profile, use_container_width=True)

    col1, col2 = st.columns(2)

    with col1:
        st.markdown("#### Average Monthly Revenue by Segment")
        rev = rfm.groupby("SegmentLabel")["MonthlyCharges"].mean().reset_index()
        rev.columns = ["Segment", "AvgMonthly"]
        fig = px.bar(rev, x="Segment", y="AvgMonthly",
                     color="Segment", color_discrete_map=SEGMENT_COLORS,
                     template="plotly_white", labels={"AvgMonthly": "Avg Monthly Charges (₹)"})
        fig.update_layout(height=300, margin=dict(t=10, b=10), showlegend=False)
        st.plotly_chart(fig, use_container_width=True)

    with col2:
        st.markdown("#### Churn Rate by Segment")
        cr = rfm.groupby("SegmentLabel")["Churn"].apply(
            lambda x: (x == "Yes").mean()).reset_index()
        cr.columns = ["Segment", "ChurnRate"]
        fig2 = px.bar(cr, x="Segment", y="ChurnRate",
                      color="Segment", color_discrete_map=SEGMENT_COLORS,
                      template="plotly_white", labels={"ChurnRate": "Churn Rate"})
        fig2.update_layout(height=300, margin=dict(t=10, b=10), showlegend=False)
        fig2.update_yaxes(tickformat=".0%")
        st.plotly_chart(fig2, use_container_width=True)

    st.markdown("#### Segment Descriptions & Actions")
    for seg, desc in SEGMENT_DESC.items():
        color = SEGMENT_COLORS[seg]
        st.markdown(f"""
        <div style="border-left:3px solid {color}; padding:0.5rem 1rem; margin-bottom:8px; background:#f9fafb; border-radius:0 8px 8px 0">
            <strong style="color:{color}">{seg}</strong> — {desc}
        </div>
        """, unsafe_allow_html=True)


def _customer_list(rfm):
    seg_filter = st.selectbox("Filter Segment", ["All"] + list(SEGMENT_COLORS.keys()))
    filtered = rfm if seg_filter == "All" else rfm[rfm["SegmentLabel"] == seg_filter]
    filtered = filtered.sort_values("Monetary", ascending=False)

    st.markdown(f"**{len(filtered):,} customers**")
    display = filtered[["CustomerID", "SegmentLabel", "Recency", "Frequency", "Monetary", "MonthlyCharges", "Churn"]].head(300)
    st.dataframe(display, use_container_width=True, height=420)

    csv = filtered.to_csv(index=False).encode("utf-8")
    st.download_button("⬇ Download Segment Data", csv, f"segment_{seg_filter}.csv", "text/csv")
