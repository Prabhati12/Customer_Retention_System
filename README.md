# 🎯 Customer Retention System

## Theme: *Data Analytics & Insights — Decision Models, Churn Prediction, Customer Segmentation*

Customer Retention System turns raw customer data into actionable retention decisions using three interconnected ML pipelines:

| Module | Technique | Output |
|--------|-----------|--------|
| **Churn Prediction** | XGBoost + SHAP explainability | Per-customer churn probability + top risk factors |
| **Customer Segmentation** | K-Means (RFM features) + PCA | 4 segments: Champions, Loyal, At-Risk, Lost |
| **Decision Engine** | Rule-based action mapping | Retention action per customer + ROI simulation |

---

## Implementation Steps

### 1. Install dependencies
```bash
pip install -r requirements.txt
```

### 2. Run the app
```bash
streamlit run app.py
```

The app auto-generates a synthetic Telco-like dataset (7,043 customers) on first run. You can also upload your own CSV.

---

## 📁 Project Structure

```
smartretain/
├── app.py                   # Streamlit entry point + navigation
├── requirements.txt
├── data/
│   └── telco_churn.csv      # Auto-generated on first run
├── models/                  # Saved models (auto-created)
│   ├── xgb_churn.pkl
│   ├── kmeans.pkl
│   └── ...
├── utils/
│   ├── data_utils.py        # Data loading, preprocessing, RFM
│   └── ml_utils.py          # Model training, SHAP, prediction
└── pages/
    ├── overview.py          # Dashboard KPIs + EDA charts
    ├── churn.py             # Churn predictions + SHAP + customer lookup
    ├── segmentation.py      # K-Means clusters + PCA scatter
    ├── decision.py          # Action engine + ROI simulator
    └── upload.py            # Upload custom CSV for predictions
```

---

## ML Pipeline Details

### Churn Prediction (XGBoost)
- **Dataset:** Synthetic IBM Telco Churn (7,043 customers, 17 features)
- **Features:** Contract type, tenure, monthly charges, internet service, payment method, etc.
- **Model:** XGBoost with `scale_pos_weight` for class imbalance
- **Explainability:** SHAP TreeExplainer — per-customer waterfall charts
- **Metrics:** ROC-AUC ~0.85, displayed live in app

### Customer Segmentation (K-Means)
- **Features:** Recency, Frequency, Monetary (RFM) + Monthly Charges
- **Clusters:** K=4, auto-labelled by churn rate + monetary value
- **Visualisation:** PCA 2D scatter, segment profile cards

### Decision Engine
- Rule-based mapping: churn probability → action tier
- **Tiers:** Urgent Outreach (>70%) → Discount (50-70%) → Email (30-50%) → Rewards (<30%)
- **ROI Simulator:** Budget slider → projected customers saved → revenue retained

---

## 🎯 Key Points

1. **SHAP Explainability** — Not just "will they churn?" but *why* (e.g., "Month-to-month contract adds 0.42 churn risk")
2. **ROI Simulator** — Drag the budget slider and watch revenue-saved update live
3. **Customer Lookup** — Type any customer ID, get instant prediction + action card
4. **Upload Your Own CSV** — Shows the solution generalises beyond one dataset
5. **End-to-End Pipeline** — Data → ML → Decision → Business Impact.

---

## 📊 Dataset

Uses a synthetically generated Telco-like dataset with realistic churn dynamics:
- Month-to-month contracts → higher churn probability
- Fiber optic + no tech support → elevated risk
- Long tenure → retention factor
- Compatible with the real [IBM Telco Churn dataset on Kaggle](https://www.kaggle.com/datasets/blastchar/telco-customer-churn)

---

## 🛠 Tech Stack

- **Python 3.10+**
- **Streamlit** — UI + dashboard
- **XGBoost** — Churn classification
- **Scikit-learn** — K-Means, PCA, preprocessing
- **SHAP** — Model explainability
- **Plotly Express** — Interactive charts
- **Pandas / NumPy** — Data pipeline
- **Joblib** — Model persistence

---