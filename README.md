# Customer Churn Prediction (Classic ML)

Predict which telecom customers are likely to leave, explain why, and turn the model into
money-saving decisions. Built with pandas and scikit-learn, with a Streamlit app on top.

## What it does

1. **Cleans** the Telco dataset (fixes the blank `TotalCharges` values, types, labels).
2. **Engineers features**: number of add-on services, average monthly spend so far, price change.
3. **Compares 4+ models** with 5-fold cross-validation: baseline, logistic regression,
   random forest, histogram gradient boosting (plus XGBoost if installed).
4. **Handles class imbalance** (about 26% churn) with class weights, and judges models by
   ROC-AUC and PR-AUC instead of plain accuracy.
5. **Tunes** the winning model with a randomized search.
6. **Picks the decision threshold** from out-of-fold predictions (best F1, and best business value).
7. **Evaluates once** on a held-out test set and saves ROC/PR curves, confusion matrix,
   model comparison, threshold trade-off, and permutation feature importance.
8. **Explains each prediction** ("month-to-month contract: odds x2.1") and suggests retention actions.
9. **Business view**: expected money saved versus contacting everyone or nobody
   (edit the assumptions in `src/config.py`).

## Project structure

    churn-prediction/
    ├── app.py                    # Streamlit app: single customer, batch CSV, performance
    ├── requirements.txt
    ├── requirements-optional.txt # xgboost (optional)
    ├── data/                     # put the Kaggle CSV here (see data/README.md)
    ├── models/                   # churn_model.joblib is saved here
    ├── reports/                  # charts and metrics.json are saved here
    ├── src/
    │   ├── config.py             # paths and business assumptions
    │   ├── dataset.py            # load + clean
    │   ├── features.py           # feature engineering
    │   ├── modeling.py           # preprocessing, models, metrics, business value
    │   ├── train.py              # compare, tune, evaluate, save
    │   ├── explain.py            # per-customer explanations + retention tips
    │   ├── predict.py            # score customers (demo or CSV)
    │   ├── eda.py                # exploratory charts
    │   └── make_sample_data.py   # synthetic data, only to test the project
    └── tests/test_churn.py       # offline tests

## Setup in VS Code (Windows)

1. Install Python 3.10 or newer and VS Code with the Python extension.
2. Extract the zip, then **File > Open Folder** and pick the folder that contains `app.py`.
3. Open the terminal (Ctrl+`) and run:

       python -m venv .venv
       .venv\Scripts\activate
       python -m pip install --upgrade pip
       pip install -r requirements.txt

4. Ctrl+Shift+P > **Python: Select Interpreter** > choose `.venv`.

Mac/Linux: activate with `source .venv/bin/activate`.

## Get the data

Download **Telco Customer Churn** from Kaggle
(https://www.kaggle.com/datasets/blastchar/telco-customer-churn) and put the CSV in `data/`.
Details are in `data/README.md`.

No dataset yet? Test the whole pipeline with synthetic data first:

    python src/make_sample_data.py
    python src/train.py --data data/sample_synthetic_churn.csv

Numbers from synthetic data are not real results.

## Run it

    python src/eda.py          # charts of who churns -> reports/eda.png
    python src/train.py        # about 1 to 2 minutes on a laptop
    python src/predict.py      # demo: two example customers with explanations
    streamlit run app.py       # web app at http://localhost:8501

Score a whole file: `python src/predict.py --csv new_customers.csv --out scored.csv`

Faster training without tuning: `python src/train.py --no_tune`.
VS Code users can press F5 and choose a configuration.

## Typical results on the real Telco data

Roughly: ROC-AUC 0.83 to 0.85, accuracy 0.74 to 0.80, and with the tuned threshold about 70%
of churners caught (recall) at 50 to 55% precision. Your exact numbers will differ slightly.
Logistic regression and gradient boosting usually end up close; the project picks the winner
automatically and shows the comparison in `reports/model_comparison.png`.

Why not just accuracy? About 73% of customers stay, so a model that always says "stay" scores
73% accuracy and catches no churners. That is why the baseline row is in the comparison.

## Notes and limitations

- The saved model is trained on 80% of the data (the other 20% is the honest test set).
- The business numbers (offer cost 50, lost customer 500, 30% save rate) are assumptions.
  Replace them with your company's real values in `src/config.py` and retrain.
- Explanations are model-agnostic "what if this feature looked like other customers'" checks,
  not SHAP values. They show association, not proof of cause.
- Customer-facing use of churn scores needs care: do not use gender or other sensitive
  attributes to treat customers differently.

## Ideas to extend

- Add SHAP plots (`pip install shap`) or calibrate probabilities.
- Try survival analysis (time until churn) with the `tenure` column.
- Track experiments with MLflow, or serve the model with FastAPI.
- Deploy the Streamlit app on Streamlit Community Cloud.
