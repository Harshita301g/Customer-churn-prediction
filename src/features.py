"""Feature engineering. The same code runs for training and for new customers."""
NUMERIC = ["tenure", "MonthlyCharges", "TotalCharges",
           "num_services", "avg_monthly_paid", "price_change"]
SERVICE_COLS = ["PhoneService", "MultipleLines", "OnlineSecurity", "OnlineBackup",
                "DeviceProtection", "TechSupport", "StreamingTV", "StreamingMovies"]


def add_features(df):
    df = df.copy()
    present = [c for c in SERVICE_COLS if c in df.columns]
    df["num_services"] = sum((df[c] == "Yes").astype(int) for c in present) if present else 0
    # what the customer paid per month on average so far, and how today's bill compares
    df["avg_monthly_paid"] = df["TotalCharges"] / df["tenure"].clip(lower=1)
    df["price_change"] = df["MonthlyCharges"] - df["avg_monthly_paid"]
    return df


def split_columns(X):
    num_cols = [c for c in NUMERIC if c in X.columns]
    cat_cols = [c for c in X.columns if c not in num_cols]
    return num_cols, cat_cols
