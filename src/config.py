"""Paths and settings."""
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data"
MODELS_DIR = ROOT / "models"
REPORTS_DIR = ROOT / "reports"

SEED = 42
TARGET = "Churn"
ID_COL = "customerID"
CANDIDATE_FILES = ["telco_churn.csv", "WA_Fn-UseC_-Telco-Customer-Churn.csv"]

# Business assumptions used to turn model quality into money (edit these!)
RETENTION_COST = 50.0    # cost of one retention offer (discount, call, gift)
CHURN_LOSS = 500.0       # revenue lost when a customer leaves
SAVE_RATE = 0.30         # share of real churners who stay after an offer
