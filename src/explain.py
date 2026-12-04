"""Model-agnostic explanation of one prediction (no SHAP needed).

For each feature we replace the customer's value with the values other customers have
(weighted by how common they are) and see how the churn odds change. A positive impact
means this feature pushes the risk UP compared with the average customer.
Impacts are in log-odds; exp(impact) is the odds multiplier shown to users.
"""
import numpy as np
import pandas as pd

from features import add_features


def _logit(p):
    p = np.clip(p, 1e-6, 1 - 1e-6)
    return np.log(p / (1 - p))


def _proba(artifact, raw_df):
    return artifact["pipeline"].predict_proba(add_features(raw_df))[:, 1]


def local_drivers(artifact, raw_row, top_k=3, min_impact=0.1):
    cols = artifact["raw_cols"]
    ref = artifact["reference"]
    base = pd.DataFrame([raw_row])[cols]
    p0 = float(_proba(artifact, base)[0])
    lp0 = float(_logit(np.array([p0]))[0])

    features = [c for c in cols if c != "TotalCharges"]
    variants, owner, weights = [], [], []
    for feat in features:
        for value, w in ref[feat]:
            v = base.copy()
            v[feat] = value
            if feat == "tenure" and "TotalCharges" in cols:  # total spend moves with tenure
                v["TotalCharges"] = float(base.iloc[0]["MonthlyCharges"]) * float(value)
            variants.append(v)
            owner.append(feat)
            weights.append(w)
    probs = _proba(artifact, pd.concat(variants, ignore_index=True))
    logits = _logit(probs)
    owner, weights = np.array(owner), np.array(weights, dtype=float)

    rows = []
    for feat in features:
        m = owner == feat
        avg = float(np.average(logits[m], weights=weights[m]))
        rows.append({"feature": feat, "customer_value": base.iloc[0][feat],
                     "impact": lp0 - avg, "odds_multiplier": float(np.exp(lp0 - avg))})
    rows.sort(key=lambda r: r["impact"], reverse=True)
    raising = [r for r in rows if r["impact"] > min_impact][:top_k]
    lowering = [r for r in rows[::-1] if r["impact"] < -min_impact][:top_k]
    return raising, lowering


def recommend(row):
    """Simple retention playbook based on the customer's profile."""
    tips = []
    if row.get("Contract") == "Month-to-month":
        tips.append("Offer a discount for moving to a 1- or 2-year contract.")
    if row.get("TechSupport") == "No":
        tips.append("Offer a free 3-month tech support trial.")
    if row.get("OnlineSecurity") == "No":
        tips.append("Offer a free online security add-on.")
    if row.get("PaymentMethod") == "Electronic check":
        tips.append("Give a small credit for switching to automatic payment.")
    if row.get("InternetService") == "Fiber optic" and float(row.get("MonthlyCharges", 0)) > 80:
        tips.append("Review their plan price; fiber customers with high bills churn more.")
    if float(row.get("tenure", 99)) < 12:
        tips.append("Add a proactive check-in call during the first year.")
    return tips or ["No specific red flags. Keep the relationship warm with regular service updates."]
