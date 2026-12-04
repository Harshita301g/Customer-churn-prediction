"""Quick exploratory charts -> reports/eda.png.   Usage: python src/eda.py [--data path]"""
import argparse

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

import config
from dataset import clean, load_raw, target_vector

ap = argparse.ArgumentParser()
ap.add_argument("--data", default=None)
a = ap.parse_args()

df = clean(load_raw(a.data))
df["churned"] = target_vector(df)
config.REPORTS_DIR.mkdir(exist_ok=True)
print(f"{len(df)} customers, overall churn rate {df['churned'].mean():.1%}\n")
for col in ("Contract", "InternetService", "PaymentMethod", "TechSupport"):
    if col in df:
        print(f"Churn rate by {col}:")
        print((df.groupby(col)["churned"].mean() * 100).round(1).to_string(), "\n")

fig, ax = plt.subplots(2, 3, figsize=(15, 8))
for axis, col in zip(ax.flat[:4], ["Contract", "InternetService", "PaymentMethod", "TechSupport"]):
    if col in df:
        (df.groupby(col)["churned"].mean() * 100).sort_values().plot.barh(ax=axis, color="#3b82c4")
        axis.set_title(f"Churn rate (%) by {col}")
        axis.set_ylabel("")
for label, color in ((0, "#3b82c4"), (1, "#d9534f")):
    sub = df[df["churned"] == label]
    ax[1, 1].hist(sub["tenure"], bins=24, alpha=0.6, color=color, label="Churn" if label else "Stay")
    ax[1, 2].hist(sub["MonthlyCharges"], bins=24, alpha=0.6, color=color, label="Churn" if label else "Stay")
ax[1, 1].set(title="Tenure (months)"); ax[1, 1].legend()
ax[1, 2].set(title="Monthly charges"); ax[1, 2].legend()
fig.tight_layout()
fig.savefig(config.REPORTS_DIR / "eda.png", dpi=120)
print(f"Saved {config.REPORTS_DIR / 'eda.png'}")
