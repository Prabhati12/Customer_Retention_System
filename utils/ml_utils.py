import numpy as np
import pandas as pd
import joblib
import os
import streamlit as st

from xgboost import XGBClassifier
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    classification_report, roc_auc_score,
    confusion_matrix, roc_curve
)
from sklearn.preprocessing import StandardScaler
import shap

from utils.data_utils import load_telco_data, preprocess, get_rfm

MODEL_DIR = "models"
os.makedirs(MODEL_DIR, exist_ok=True)


@st.cache_resource
def get_churn_model():
    """Train or load XGBoost churn model."""
    paths = {
        "model": f"{MODEL_DIR}/xgb_churn.pkl",
        "encoders": f"{MODEL_DIR}/encoders.pkl",
        "scaler": f"{MODEL_DIR}/scaler.pkl",
        "features": f"{MODEL_DIR}/features.pkl",
        "metrics": f"{MODEL_DIR}/metrics.pkl",
    }

    if all(os.path.exists(p) for p in paths.values()):
        model = joblib.load(paths["model"])
        encoders = joblib.load(paths["encoders"])
        scaler = joblib.load(paths["scaler"])
        features = joblib.load(paths["features"])
        metrics = joblib.load(paths["metrics"])
        return model, encoders, scaler, features, metrics

    df = load_telco_data()
    X, y, encoders, scaler, features = preprocess(df)

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    model = XGBClassifier(
        n_estimators=200,
        max_depth=5,
        learning_rate=0.08,
        subsample=0.8,
        colsample_bytree=0.8,
        use_label_encoder=False,
        eval_metric="logloss",
        random_state=42,
        scale_pos_weight=(y_train == 0).sum() / (y_train == 1).sum()
    )
    model.fit(X_train, y_train, eval_set=[(X_test, y_test)], verbose=False)

    y_pred = model.predict(X_test)
    y_prob = model.predict_proba(X_test)[:, 1]
    fpr, tpr, thresholds = roc_curve(y_test, y_prob)

    metrics = {
        "auc": round(roc_auc_score(y_test, y_prob), 4),
        "report": classification_report(y_test, y_pred, output_dict=True),
        "conf_matrix": confusion_matrix(y_test, y_pred),
        "fpr": fpr,
        "tpr": tpr,
        "X_test": X_test,
        "y_test": y_test,
        "y_prob": y_prob,
    }

    joblib.dump(model, paths["model"])
    joblib.dump(encoders, paths["encoders"])
    joblib.dump(scaler, paths["scaler"])
    joblib.dump(features, paths["features"])
    joblib.dump(metrics, paths["metrics"])

    return model, encoders, scaler, features, metrics


@st.cache_resource
def get_segmentation_model():
    """Train or load K-Means segmentation model."""
    paths = {
        "km": f"{MODEL_DIR}/kmeans.pkl",
        "pca": f"{MODEL_DIR}/pca.pkl",
        "sc": f"{MODEL_DIR}/rfm_scaler.pkl",
        "rfm": f"{MODEL_DIR}/rfm_data.pkl",
    }

    if all(os.path.exists(p) for p in paths.values()):
        km = joblib.load(paths["km"])
        pca = joblib.load(paths["pca"])
        sc = joblib.load(paths["sc"])
        rfm = joblib.load(paths["rfm"])
        return km, pca, sc, rfm

    df = load_telco_data()
    rfm = get_rfm(df)

    features = ["Recency", "Frequency", "Monetary", "MonthlyCharges"]
    sc = StandardScaler()
    X_sc = sc.fit_transform(rfm[features])

    km = KMeans(n_clusters=4, random_state=42, n_init=10)
    rfm["Segment"] = km.fit_predict(X_sc)

    seg_stats = rfm.groupby("Segment").agg(
        churn_rate=("Churn", lambda x: (x == "Yes").mean()),
        avg_monetary=("Monetary", "mean"),
        avg_recency=("Recency", "mean"),
    ).reset_index()

    label_map = {}
    sorted_by_churn = seg_stats.sort_values("churn_rate")
    labels = ["Champions", "Loyal", "At-Risk", "Lost"]
    for i, (_, row) in enumerate(sorted_by_churn.iterrows()):
        label_map[row["Segment"]] = labels[i]

    rfm["SegmentLabel"] = rfm["Segment"].map(label_map)

    pca = PCA(n_components=2, random_state=42)
    coords = pca.fit_transform(X_sc)
    rfm["PCA1"] = coords[:, 0]
    rfm["PCA2"] = coords[:, 1]

    joblib.dump(km, paths["km"])
    joblib.dump(pca, paths["pca"])
    joblib.dump(sc, paths["sc"])
    joblib.dump(rfm, paths["rfm"])

    return km, pca, sc, rfm


@st.cache_data
def get_shap_values(sample_size=300):
    """Compute SHAP values on a sample."""
    model, _, _, features, metrics = get_churn_model()
    X_test = metrics["X_test"]
    sample = X_test.sample(min(sample_size, len(X_test)), random_state=42)
    explainer = shap.TreeExplainer(model)
    shap_vals = explainer.shap_values(sample)
    return shap_vals, sample, features


@st.cache_data
def predict_single_customer(customer_id):
    """Predict churn probability for one customer by ID."""
    df = load_telco_data()
    row = df[df["customerID"] == customer_id]
    if row.empty:
        return None

    model, encoders, scaler, features, _ = get_churn_model()
    from utils.data_utils import preprocess
    X, _, _, _, _ = preprocess(row, fit=False, encoders=encoders, scaler=scaler)
    X = X[features]

    prob = model.predict_proba(X)[0][1]
    explainer = shap.TreeExplainer(model)
    shap_vals = explainer.shap_values(X)

    shap_df = pd.DataFrame({
        "Feature": features,
        "SHAP": shap_vals[0],
        "Value": X.values[0],
    }).sort_values("SHAP", key=abs, ascending=False)

    raw = row.iloc[0].to_dict()
    return {
        "prob": prob,
        "shap_df": shap_df,
        "raw": raw,
        "customer_id": customer_id,
    }
