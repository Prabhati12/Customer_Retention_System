import streamlit as st
import plotly.graph_objects as go
import plotly.express as px
import pandas as pd
import numpy as np
from utils.data_utils import load_telco_data
from utils.ml_utils import get_churn_model, get_segmentation_model
from utils.data_utils import preprocess


ACTION_RULES = [
    {"risk_min": 0.70, "risk_max": 1.00, "action": "🚨 Urgent Human Outreach",
     "cost_per_customer": 800, "success_rate": 0.55, "description": "Personal call + custom retention offer"},
    {"risk_min": 0.50, "risk_max": 0.70, "action": "💳 Loyalty Discount 20%",
     "cost_per_customer": 300, "success_rate": 0.45, "description": "Automated discount + contract upgrade incentive"},
    {"risk_min": 0.30, "risk_max": 0.50, "action": "📧 Proactive Email Campaign",
     "cost_per_customer": 50,  "success_rate": 0.35, "description": "Feature highlights + satisfaction survey"},
    {"risk_min": 0.00, "risk_max": 0.30, "action": "✅ Loyalty Rewards",
     "cost_per_customer": 100, "success_rate": 0.20, "description": "Points programme, no intervention needed"},
]


def show():
    st.markdown("## ⚡ Decision Engine")
    st.markdown("Maps every customer's churn risk to a specific retention action — with ROI projections.")

    df = load_telco_data()
    model, encoders, scaler, features, _ = get_churn_model()
    X, y, _, _, _ = preprocess(df, fit=False, encoders=encoders, scaler=scaler)
    X = X[features]
    probs = model.predict_proba(X)[:, 1]

    decisions = []
    for i, (prob, (_, row)) in enumerate(zip(probs, df.iterrows())):
        for rule in ACTION_RULES:
            if rule["risk_min"] <= prob < rule["risk_max"]:
                decisions.append({
                    "CustomerID": row["customerID"],
                    "ChurnProbability": round(prob, 4),
                    "Action": rule["action"],
                    "CostPerCustomer": rule["cost_per_customer"],
                    "SuccessRate": rule["success_rate"],
                    "MonthlyRevenue": row["MonthlyCharges"],
                    "Description": rule["description"],
                })
                break

    decisions_df = pd.DataFrame(decisions)

    tab1, tab2 = st.tabs(["💰 ROI Simulator", "📋 Action Plan"])

    with tab1:
        _roi_simulator(decisions_df)
    with tab2:
        _action_plan(decisions_df)


def _roi_simulator(df):
    st.markdown("### 💰 Retention ROI Simulator")
    st.markdown("Adjust your intervention budget and see projected revenue saved.")

    col1, col2 = st.columns([1, 2])

    with col1:
        budget = st.slider("Monthly Retention Budget (₹)", 10_000, 500_000, 100_000, 5000,
                           format="₹%d")
        avg_lifetime = st.slider("Avg Customer Lifetime (months)", 6, 36, 18)
        st.markdown("---")
        st.markdown("**Action Cost Assumptions**")
        for rule in ACTION_RULES:
            st.markdown(f"- {rule['action'].split()[0]} {rule['action'].split()[1]}: ₹{rule['cost_per_customer']}/customer")

    with col2:
        
        tier_results = []
        remaining_budget = budget

        for rule in ACTION_RULES:
            tier_df = df[df["Action"] == rule["action"]].copy()
            tier_df = tier_df.sort_values("ChurnProbability", ascending=False)

            max_customers = int(remaining_budget / rule["cost_per_customer"]) if rule["cost_per_customer"] > 0 else len(tier_df)
            targeted = tier_df.head(max_customers)
            cost = len(targeted) * rule["cost_per_customer"]
            saved = int(len(targeted) * rule["success_rate"])
            revenue_saved = saved * targeted["MonthlyRevenue"].mean() * avg_lifetime if len(targeted) > 0 else 0
            remaining_budget -= cost

            tier_results.append({
                "Action": rule["action"],
                "Customers Targeted": len(targeted),
                "Estimated Cost (₹)": int(cost),
                "Customers Saved": saved,
                "Revenue Retained (₹)": int(revenue_saved),
            })

        res_df = pd.DataFrame(tier_results)
        total_cost = res_df["Estimated Cost (₹)"].sum()
        total_saved = res_df["Customers Saved"].sum()
        total_revenue = res_df["Revenue Retained (₹)"].sum()
        roi = (total_revenue - total_cost) / total_cost * 100 if total_cost > 0 else 0

        
        k1, k2, k3, k4 = st.columns(4)
        k1.metric("Total Budget Used", f"₹{total_cost:,.0f}")
        k2.metric("Customers Targeted", f"{res_df['Customers Targeted'].sum():,}")
        k3.metric("Est. Customers Saved", f"{total_saved:,}")
        k4.metric("ROI", f"{roi:.0f}%", delta="projected" if roi > 0 else "loss")

        st.dataframe(res_df, use_container_width=True)

        
        st.markdown("#### Revenue Impact Waterfall")
        fig = go.Figure(go.Waterfall(
            name="Revenue Impact",
            orientation="v",
            measure=["relative"] * 4 + ["total"],
            x=[r["Action"].split()[1] for r in tier_results] + ["Net Impact"],
            y=[r["Revenue Retained (₹)"] - r["Estimated Cost (₹)"] for r in tier_results] + [0],
            text=[f"₹{(r['Revenue Retained (₹)'] - r['Estimated Cost (₹)']):,.0f}" for r in tier_results] + [f"₹{total_revenue - total_cost:,.0f}"],
            textposition="outside",
            connector={"line": {"color": "rgb(63,63,63)"}},
            increasing={"marker": {"color": "#10b981"}},
            decreasing={"marker": {"color": "#ef4444"}},
            totals={"marker": {"color": "#3b82f6"}},
        ))
        fig.update_layout(template="plotly_white", height=350, margin=dict(t=30, b=10))
        st.plotly_chart(fig, use_container_width=True)


def _action_plan(df):
    st.markdown("### 📋 Customer Action Plan")

    action_filter = st.selectbox("Filter by Action", ["All"] + df["Action"].unique().tolist())
    filtered = df if action_filter == "All" else df[df["Action"] == action_filter]
    filtered = filtered.sort_values("ChurnProbability", ascending=False)

    st.markdown(f"**{len(filtered):,} customers in plan**")
    st.dataframe(
        filtered[["CustomerID", "ChurnProbability", "Action", "MonthlyRevenue", "Description"]].head(300),
        use_container_width=True, height=420
    )

    
    col1, col2 = st.columns(2)
    with col1:
        action_counts = df["Action"].value_counts().reset_index()
        action_counts.columns = ["Action", "Count"]
        fig = px.pie(action_counts, names="Action", values="Count",
                     title="Action Distribution", hole=0.5,
                     template="plotly_white")
        fig.update_layout(height=300, margin=dict(t=40, b=10))
        st.plotly_chart(fig, use_container_width=True)

    with col2:
        rev_by_action = df.groupby("Action")["MonthlyRevenue"].sum().reset_index()
        rev_by_action.columns = ["Action", "TotalMonthlyRevenue"]
        fig2 = px.bar(rev_by_action, x="Action", y="TotalMonthlyRevenue",
                      color="Action", template="plotly_white",
                      labels={"TotalMonthlyRevenue": "Monthly Revenue at Risk (₹)"},
                      title="Revenue at Risk per Action Tier")
        fig2.update_layout(height=300, margin=dict(t=40, b=10), showlegend=False)
        fig2.update_xaxes(tickangle=-20)
        st.plotly_chart(fig2, use_container_width=True)

    csv = filtered.to_csv(index=False).encode("utf-8")
    st.download_button("⬇ Download Action Plan CSV", csv, "action_plan.csv", "text/csv")
