"""Offline tests on synthetic data.  Run: python tests/test_churn.py"""
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

import pandas as pd

from dataset import clean, target_vector
from explain import local_drivers, recommend
from features import add_features
from make_sample_data import generate
from predict import risk_level, score_dataframe
from train import train


def test_clean_and_features():
    raw = generate(500, seed=1)
    assert (raw["TotalCharges"] == " ").sum() == 11          # blanks like the real file
    df = clean(raw)
    assert "customerID" not in df.columns
    assert df["TotalCharges"].notna().all()                   # blanks repaired
    assert set(df["SeniorCitizen"].unique()) <= {"Yes", "No"}
    X = add_features(df.drop(columns=["Churn"]))
    assert {"num_services", "avg_monthly_paid", "price_change"} <= set(X.columns)
    assert set(target_vector(df).unique()) == {0, 1}


def test_train_predict_explain():
    with tempfile.TemporaryDirectory() as t:
        t = Path(t)
        generate(2500, seed=3).to_csv(t / "d.csv", index=False)
        art = train(str(t / "d.csv"), tune=False, cv=3, models_dir=t / "m", reports_dir=t / "r")
        assert (t / "m" / "churn_model.joblib").exists()
        assert (t / "r" / "roc_pr.png").exists() and (t / "r" / "metrics.json").exists()
        auc = art["metrics"]["at_f1_threshold"]["roc_auc"]
        assert auc > 0.75, auc                               # model learned real signal
        assert 0.05 <= art["threshold"] <= 0.95

        new = generate(50, seed=9).drop(columns=["Churn"])
        scored = score_dataframe(art, new)
        assert len(scored) == 50 and scored["churn_probability"].between(0, 1).all()
        assert set(scored["risk_level"]) <= {"Low", "Medium", "High"}

        risky = clean(new).iloc[0].to_dict()
        risky.update(Contract="Month-to-month", tenure=2, InternetService="Fiber optic",
                     PaymentMethod="Electronic check", TechSupport="No", OnlineSecurity="No")
        safe = dict(risky, Contract="Two year", tenure=60, InternetService="DSL",
                    PaymentMethod="Bank transfer (automatic)", TechSupport="Yes",
                    OnlineSecurity="Yes")
        for r in (risky, safe):
            r["TotalCharges"] = r["MonthlyCharges"] * r["tenure"]
        p_risky = score_dataframe(art, pd.DataFrame([risky]))["churn_probability"][0]
        p_safe = score_dataframe(art, pd.DataFrame([safe]))["churn_probability"][0]
        assert p_risky > p_safe + 0.3, (p_risky, p_safe)

        up, down = local_drivers(art, risky)
        assert any(r["feature"] == "Contract" for r in up)
        assert recommend(risky)
    assert risk_level(0.9, 0.5) == "High" and risk_level(0.1, 0.5) == "Low"


if __name__ == "__main__":
    test_clean_and_features()
    test_train_predict_explain()
    print("All tests passed.")
