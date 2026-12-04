"""Score customers with the trained model.

Usage:
    python src/predict.py                                  # demo with 2 example customers
    python src/predict.py --csv new_customers.csv --out scored.csv
"""
import argparse

import joblib
import pandas as pd

import config
from dataset import clean
from explain import local_drivers, recommend
from features import add_features


def load_artifact(path=None):
    path = path or config.MODELS_DIR / "churn_model.joblib"
    if not path.exists():
        raise SystemExit("No trained model found. Run: python src/train.py")
    return joblib.load(path)


def risk_level(p, thr):
    return "High" if p >= thr else ("Medium" if p >= 0.6 * thr else "Low")


def score_dataframe(artifact, raw_df):
    df = clean(raw_df)
    X = add_features(df[artifact["raw_cols"]])
    p = artifact["pipeline"].predict_proba(X)[:, 1]
    thr = artifact["threshold"]
    out = raw_df.copy()
    out["churn_probability"] = p.round(4)
    out["risk_level"] = [risk_level(v, thr) for v in p]
    out["predicted_churn"] = (p >= thr).astype(int)
    return out


DEMO = [
    {"name": "New month-to-month fiber customer", "gender": "Female", "SeniorCitizen": "No",
     "Partner": "No", "Dependents": "No", "tenure": 3, "PhoneService": "Yes",
     "MultipleLines": "No", "InternetService": "Fiber optic", "OnlineSecurity": "No",
     "OnlineBackup": "No", "DeviceProtection": "No", "TechSupport": "No", "StreamingTV": "Yes",
     "StreamingMovies": "Yes", "Contract": "Month-to-month", "PaperlessBilling": "Yes",
     "PaymentMethod": "Electronic check", "MonthlyCharges": 95.0, "TotalCharges": 285.0},
    {"name": "Loyal two-year DSL customer", "gender": "Male", "SeniorCitizen": "No",
     "Partner": "Yes", "Dependents": "Yes", "tenure": 60, "PhoneService": "Yes",
     "MultipleLines": "No", "InternetService": "DSL", "OnlineSecurity": "Yes",
     "OnlineBackup": "Yes", "DeviceProtection": "Yes", "TechSupport": "Yes",
     "StreamingTV": "No", "StreamingMovies": "No", "Contract": "Two year",
     "PaperlessBilling": "No", "PaymentMethod": "Bank transfer (automatic)",
     "MonthlyCharges": 64.0, "TotalCharges": 3840.0},
]

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", help="CSV of customers (same columns as the training data)")
    ap.add_argument("--out", default="scored_customers.csv")
    a = ap.parse_args()
    art = load_artifact()
    if a.csv:
        scored = score_dataframe(art, pd.read_csv(a.csv))
        scored.to_csv(a.out, index=False)
        print(scored["risk_level"].value_counts().to_string())
        print(f"Saved {len(scored)} scored customers to {a.out}")
    else:
        for d in DEMO:
            row = {k: v for k, v in d.items() if k != "name"}
            res = score_dataframe(art, pd.DataFrame([row])).iloc[0]
            print(f"\n{d['name']}: churn probability {res['churn_probability']:.0%} "
                  f"({res['risk_level']} risk)")
            up, down = local_drivers(art, row)
            for r in up:
                print(f"   raises risk:  {r['feature']} = {r['customer_value']}  (odds x{r['odds_multiplier']:.1f})")
            for r in down:
                print(f"   lowers risk:  {r['feature']} = {r['customer_value']}  (odds x{r['odds_multiplier']:.1f})")
            print("   suggested actions:", "; ".join(recommend(row)))
