"""Load and clean the Telco churn data."""
from pathlib import Path

import pandas as pd

from config import CANDIDATE_FILES, DATA_DIR, ID_COL, ROOT, TARGET


def find_data_file(path=None):
    if path:
        for cand in (Path(path), ROOT / path):
            if cand.exists():
                return cand
        raise SystemExit(f"Data file not found: {path}")
    for name in CANDIDATE_FILES:
        if (DATA_DIR / name).exists():
            return DATA_DIR / name
    raise SystemExit(
        "No dataset found in data/.\n"
        "  Option A: download the Kaggle 'Telco Customer Churn' CSV into data/ (see data/README.md)\n"
        "  Option B: python src/make_sample_data.py, then add: --data data/sample_synthetic_churn.csv")


def load_raw(path=None):
    f = find_data_file(path)
    print(f"Reading {f}")
    return pd.read_csv(f)


def clean(df):
    """Fix types. Works on training data and on new customers (no Churn column needed)."""
    df = df.copy()
    df.columns = [str(c).strip() for c in df.columns]
    if ID_COL in df.columns:
        df = df.drop(columns=[ID_COL])
    for col in ("tenure", "MonthlyCharges"):
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce")
    if "TotalCharges" in df.columns:
        df["TotalCharges"] = pd.to_numeric(df["TotalCharges"], errors="coerce")  # blanks -> NaN
    elif {"tenure", "MonthlyCharges"} <= set(df.columns):
        df["TotalCharges"] = df["MonthlyCharges"] * df["tenure"]
    if {"tenure", "MonthlyCharges", "TotalCharges"} <= set(df.columns):
        missing = df["TotalCharges"].isna()
        df.loc[missing, "TotalCharges"] = df.loc[missing, "MonthlyCharges"] * df.loc[missing, "tenure"]
    if "SeniorCitizen" in df.columns:
        df["SeniorCitizen"] = (df["SeniorCitizen"].astype(str).str.strip()
                               .replace({"0": "No", "1": "Yes", "0.0": "No", "1.0": "Yes"}))
    return df


def target_vector(df):
    return (df[TARGET].astype(str).str.strip().str.lower() == "yes").astype(int)
