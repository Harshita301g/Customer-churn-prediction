# Dataset

## Option A: real data (recommended)
1. Download "Telco Customer Churn" from Kaggle:
   https://www.kaggle.com/datasets/blastchar/telco-customer-churn
2. Unzip it and put the CSV in this folder. Either file name works:
   - `WA_Fn-UseC_-Telco-Customer-Churn.csv` (original name), or
   - `telco_churn.csv`

It has 7,043 customers and 21 columns (services, contract, charges, and the `Churn` label).

## Option B: synthetic data (only to test that the project runs)
    python src/make_sample_data.py
creates `data/sample_synthetic_churn.csv`. Use it with `--data data/sample_synthetic_churn.csv`.
The numbers you get from it are NOT real results. Do not report them as such.
