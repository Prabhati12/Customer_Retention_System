import streamlit as st

st.set_page_config(
    page_title="Customer Retention System",
    layout="wide",
    initial_sidebar_state="expanded"
)

st.markdown("""
<style>
    .main-header {
        font-size: 2.2rem;
        font-weight: 700;
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        margin-bottom: 0.2rem;
    }
    .sub-header {
        font-size: 1rem;
        color: #6b7280;
        margin-bottom: 2rem;
    }
    .metric-card {
        background: linear-gradient(135deg, #f8f9ff 0%, #f0f4ff 100%);
        border: 1px solid #e5e7eb;
        border-radius: 12px;
        padding: 1.2rem;
        text-align: center;
    }
    .risk-high { color: #ef4444; font-weight: 700; }
    .risk-med  { color: #f59e0b; font-weight: 700; }
    .risk-low  { color: #10b981; font-weight: 700; }
    .action-badge {
        display: inline-block;
        padding: 4px 12px;
        border-radius: 20px;
        font-size: 0.8rem;
        font-weight: 600;
    }
    div[data-testid="stSidebarNav"] { display: none; }
</style>
""", unsafe_allow_html=True)


st.sidebar.markdown("## Customer Retention System")
st.sidebar.divider()

page = st.sidebar.radio(
    "Navigate",
    ["🏠 Overview", "🔍 Churn Prediction", "👥 Segmentation", "⚡ Decision Engine", "📈 Market Research", "📤 Upload Your Data"],
    label_visibility="collapsed"
)

st.sidebar.divider()
st.sidebar.markdown("**Dataset:** IBM Telco Churn")
st.sidebar.markdown("**Model:** XGBoost + K-Means")
st.sidebar.markdown("**Records:** 7,043 customers")

# pages
if page == "🏠 Overview":
    from pages.overview import show
    show()
elif page == "🔍 Churn Prediction":
    from pages.churn import show
    show()
elif page == "👥 Segmentation":
    from pages.segmentation import show
    show()
elif page == "⚡ Decision Engine":
    from pages.decision import show
    show()
elif page == "📈 Market Research":
    from pages.market_research import show
    show()
elif page == "📤 Upload Your Data":
    from pages.upload import show
    show()
