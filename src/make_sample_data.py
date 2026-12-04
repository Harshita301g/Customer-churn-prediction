"""Create a SYNTHETIC Telco-like dataset to test that the project runs.

The numbers you get from it are not real results.
"""
import string
from pathlib import Path

import numpy as np
import pandas as pd


def generate(n=7043, seed=42, target_rate=0.265):
    rng = np.random.default_rng(seed)

    def pick(options, p=None):
        return rng.choice(options, n, p=p)

    gender = pick(["Male", "Female"])
    senior = (rng.random(n) < 0.16).astype(int)
    partner = pick(["Yes", "No"], [0.48, 0.52])
    dependents = pick(["No", "Yes"], [0.70, 0.30])
    contract = pick(["Month-to-month", "One year", "Two year"], [0.55, 0.21, 0.24])
    scale = np.select([contract == "Month-to-month", contract == "One year"], [14, 34], 50)
    tenure = np.clip(np.round(rng.exponential(scale)) + 1, 1, 72).astype(int)
    internet = pick(["DSL", "Fiber optic", "No"], [0.34, 0.44, 0.22])
    phone = pick(["Yes", "No"], [0.9, 0.1])
    multi = np.where(phone == "No", "No phone service", pick(["Yes", "No"], [0.47, 0.53]))

    def addon(p_yes):
        return np.where(internet == "No", "No internet service",
                        np.where(rng.random(n) < p_yes, "Yes", "No"))

    fiber = internet == "Fiber optic"
    sec = addon(np.where(fiber, 0.20, 0.45))
    backup = addon(0.35)
    protect = addon(0.35)
    tech = addon(np.where(fiber, 0.20, 0.45))
    tv = addon(0.45)
    movies = addon(0.45)
    n_addons = sum((a == "Yes").astype(int) for a in [sec, backup, protect, tech, tv, movies])

    monthly = (18 + (phone == "Yes") * 2 + np.select([internet == "DSL", fiber], [24, 50], 0)
               + n_addons * 5.5 + (multi == "Yes") * 4 + rng.normal(0, 3, n))
    monthly = np.clip(monthly, 18.25, 118.75).round(2)
    paperless = pick(["Yes", "No"], [0.59, 0.41])
    payment = pick(["Electronic check", "Mailed check", "Bank transfer (automatic)",
                    "Credit card (automatic)"], [0.34, 0.23, 0.22, 0.21])

    z = (-0.6
         + (contract == "Month-to-month") * 1.1 - (contract == "Two year") * 1.2
         + fiber * 0.8 - (internet == "No") * 0.7
         - 0.035 * tenure + 0.012 * (monthly - 65)
         + (payment == "Electronic check") * 0.6
         + (tech == "No") * 0.4 + (sec == "No") * 0.35
         + senior * 0.3 - (partner == "Yes") * 0.2 - (dependents == "Yes") * 0.2
         + (paperless == "Yes") * 0.25)
    lo, hi = -6.0, 6.0  # find the intercept shift that gives the target churn rate
    for _ in range(40):
        mid = (lo + hi) / 2
        if (1 / (1 + np.exp(-(z + mid)))).mean() < target_rate:
            lo = mid
        else:
            hi = mid
    churn = rng.random(n) < 1 / (1 + np.exp(-(z + (lo + hi) / 2)))

    total = (monthly * tenure * rng.uniform(0.96, 1.04, n)).round(2).astype(object)
    zero = rng.choice(n, 11, replace=False)  # like the real file: blank TotalCharges, tenure 0
    tenure[zero] = 0
    total[zero] = " "

    letters = rng.choice(list(string.ascii_uppercase), (n, 5))
    ids = [f"{i % 10000:04d}-{''.join(l)}" for i, l in enumerate(letters)]
    return pd.DataFrame({
        "customerID": ids, "gender": gender, "SeniorCitizen": senior, "Partner": partner,
        "Dependents": dependents, "tenure": tenure, "PhoneService": phone, "MultipleLines": multi,
        "InternetService": internet, "OnlineSecurity": sec, "OnlineBackup": backup,
        "DeviceProtection": protect, "TechSupport": tech, "StreamingTV": tv,
        "StreamingMovies": movies, "Contract": contract, "PaperlessBilling": paperless,
        "PaymentMethod": payment, "MonthlyCharges": monthly, "TotalCharges": total,
        "Churn": np.where(churn, "Yes", "No")})


if __name__ == "__main__":
    out = Path(__file__).resolve().parent.parent / "data" / "sample_synthetic_churn.csv"
    df = generate()
    df.to_csv(out, index=False)
    print(f"Wrote {len(df)} SYNTHETIC rows to {out} (churn rate {(df.Churn == 'Yes').mean():.1%})")
    print("Use it with:  python src/train.py --data data/sample_synthetic_churn.csv")
    print("These are not real results. Use the Kaggle dataset for real ones.")
