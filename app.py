"""Streamlit app for churn prediction.   Run:  streamlit run app.py"""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src"))

import pandas as pd
import streamlit as st

import config
from explain import local_drivers, recommend
from predict import load_artifact, risk_level, score_dataframe

st.set_page_config(page_title="Customer Churn Prediction", page_icon="📉", layout="wide")


@st.cache_resource
def get_artifact():
    return load_artifact()


if not (config.MODELS_DIR / "churn_model.joblib").exists():
    st.title("📉 Customer Churn Prediction")
    st.error("No trained model found yet.")
    st.markdown("Train one first, then refresh this page:\n```\npython src/train.py\n```")
    st.stop()

art = get_artifact()
thr = art["threshold"]
st.title("📉 Customer Churn Prediction")
st.caption(f"Model: **{art['model_name']}**  ·  ROC-AUC on unseen customers: "
           f"**{art['metrics']['at_f1_threshold']['roc_auc']:.3f}**")

tab_one, tab_batch, tab_perf = st.tabs(["Single customer", "Batch scoring", "Model performance"])

# ---------------- single customer ----------------
with tab_one:
    st.write("Describe a customer to estimate how likely they are to leave.")
    row = {}
    cols = st.columns(3)
    visible = [c for c in art["raw_cols"] if c != "TotalCharges"]
    for i, col in enumerate(visible):
        with cols[i % 3]:
            if col in art["categories"]:
                options = art["categories"][col]
                default = art["raw_defaults"][col]
                row[col] = st.selectbox(col, options,
                                        index=options.index(default) if default in options else 0)
            else:
                lo, hi = art["numeric_ranges"].get(col, (0.0, 100.0))
                default = art["raw_defaults"][col]
                if col == "tenure":
                    row[col] = st.slider("tenure (months with the company)", int(lo), int(hi),
                                         int(round(default)))
                else:
                    row[col] = st.slider(col, float(lo), float(hi), float(round(default, 2)))
    # keep related fields consistent
    if "InternetService" in row and row["InternetService"] == "No":
        for c in ("OnlineSecurity", "OnlineBackup", "DeviceProtection", "TechSupport",
                  "StreamingTV", "StreamingMovies"):
            if c in row and "No internet service" in art["categories"].get(c, []):
                row[c] = "No internet service"
    if "PhoneService" in row and row["PhoneService"] == "No" and "MultipleLines" in row:
        row["MultipleLines"] = "No phone service"
    row["TotalCharges"] = float(row["MonthlyCharges"]) * float(row["tenure"])

    if st.button("Predict churn risk", type="primary"):
        res = score_dataframe(art, pd.DataFrame([row])).iloc[0]
        p = float(res["churn_probability"])
        level = res["risk_level"]
        left, right = st.columns([1, 2])
        with left:
            st.metric("Churn probability", f"{p:.0%}")
            {"High": st.error, "Medium": st.warning, "Low": st.success}[level](f"{level} risk")
        with right:
            raising, lowering = local_drivers(art, row, top_k=4)
            st.markdown("**What raises the risk**")
            for r in raising or []:
                st.write(f"🔺 {r['feature']} = {r['customer_value']}  "
                         f"(odds ×{r['odds_multiplier']:.1f} vs the average customer)")
            if not raising:
                st.write("Nothing stands out.")
            st.markdown("**What lowers the risk**")
            for r in lowering or []:
                st.write(f"🔻 {r['feature']} = {r['customer_value']}  "
                         f"(odds ×{r['odds_multiplier']:.1f} vs the average customer)")
            if not lowering:
                st.write("Nothing stands out.")
        if level != "Low":
            st.markdown("**Suggested retention actions**")
            for tip in recommend(row):
                st.write(f"• {tip}")

# ---------------- batch scoring ----------------
with tab_batch:
    st.write("Upload a CSV with the same columns as the training data (the `Churn` column "
             "is not needed).")
    up = st.file_uploader("Customer CSV", type="csv")
    if up is not None:
        try:
            scored = score_dataframe(art, pd.read_csv(up))
        except Exception as e:
            st.error(f"Could not score this file: {e}")
        else:
            counts = scored["risk_level"].value_counts()
            a, b, c = st.columns(3)
            a.metric("High risk", int(counts.get("High", 0)))
            b.metric("Medium risk", int(counts.get("Medium", 0)))
            c.metric("Low risk", int(counts.get("Low", 0)))
            ranked = scored.sort_values("churn_probability", ascending=False)
            st.dataframe(ranked.head(50), use_container_width=True)
            st.download_button("Download all scored customers (CSV)",
                               ranked.to_csv(index=False), "scored_customers.csv", "text/csv")

# ---------------- model performance ----------------
with tab_perf:
    m = art["metrics"]
    t = m["at_f1_threshold"]
    a, b, c, d = st.columns(4)
    a.metric("ROC-AUC", f"{t['roc_auc']:.3f}")
    b.metric("Recall (churners caught)", f"{t['recall']:.0%}")
    c.metric("Precision", f"{t['precision']:.0%}")
    d.metric("F1", f"{t['f1']:.2f}")
    st.caption(f"Measured on {m['n_test']} customers the model never saw, using decision "
               f"threshold {t['threshold']:.2f}.")
    biz = m["business"]
    st.markdown(
        f"**Business view** (assumptions: offer costs {biz['assumptions']['retention_cost']:.0f}, "
        f"a lost customer costs {biz['assumptions']['churn_loss']:.0f}, "
        f"{biz['assumptions']['save_rate']:.0%} of churners accept the offer): "
        f"using the model gains **{biz['model_at_f1_threshold']:,.0f}** on the test customers, "
        f"versus **{biz['contact_everyone']:,.0f}** for contacting everyone.")
    for img in ("roc_pr.png", "confusion_matrix.png", "feature_importance.png",
                "model_comparison.png"):
        f = config.REPORTS_DIR / img
        if f.exists():
            st.image(str(f))
