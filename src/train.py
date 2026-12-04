"""Train, compare, tune and evaluate churn models.

Usage:
    python src/train.py                                   # real Kaggle data in data/
    python src/train.py --data data/sample_synthetic_churn.csv
    python src/train.py --no_tune                         # faster
"""
import argparse
import json
import warnings

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.inspection import permutation_importance
from sklearn.metrics import (ConfusionMatrixDisplay, PrecisionRecallDisplay,
                             RocCurveDisplay)
from sklearn.model_selection import (RandomizedSearchCV, StratifiedKFold, cross_val_predict,
                                     cross_validate, train_test_split)

import config
from dataset import clean, load_raw, target_vector
from features import add_features, split_columns
from modeling import (best_thresholds, build_preprocessor, business_value, candidate_models,
                      make_pipeline, metrics_at)

warnings.filterwarnings("ignore")


def _typical_values(X_raw):
    """Most common value (categorical) or median (numeric) of each raw column."""
    out = {}
    for c in X_raw.columns:
        if pd.api.types.is_numeric_dtype(X_raw[c]):
            out[c] = float(X_raw[c].median())
        else:
            out[c] = str(X_raw[c].mode().iloc[0])
    return out


def _reference_distributions(X_raw):
    """Values other customers have, with weights. Used to explain single predictions."""
    ref = {}
    for c in X_raw.columns:
        if pd.api.types.is_numeric_dtype(X_raw[c]):
            qs = np.unique(X_raw[c].quantile(np.arange(0.05, 1.0, 0.1)).round(2))
            ref[c] = [(float(q), 1.0 / len(qs)) for q in qs]
        else:
            freq = X_raw[c].astype(str).value_counts(normalize=True)
            ref[c] = [(str(k), float(v)) for k, v in freq.items()]
    return ref


def train(data_path=None, tune=True, test_size=0.2, cv=5, seed=config.SEED,
          models_dir=config.MODELS_DIR, reports_dir=config.REPORTS_DIR):
    models_dir.mkdir(exist_ok=True)
    reports_dir.mkdir(exist_ok=True)

    df = clean(load_raw(data_path))
    y = target_vector(df)
    X_raw = df.drop(columns=[config.TARGET])
    X = add_features(X_raw)
    num_cols, cat_cols = split_columns(X)
    print(f"{len(X)} customers, {X.shape[1]} features, churn rate {y.mean():.1%}")

    X_tr, X_te, y_tr, y_te = train_test_split(
        X, y, test_size=test_size, stratify=y, random_state=seed)
    skf = StratifiedKFold(cv, shuffle=True, random_state=seed)
    pre = build_preprocessor(num_cols, cat_cols)
    models = candidate_models(y_tr, seed)

    # ---- 1. compare models with cross-validation (training data only) ----
    print(f"\nComparing {len(models)} models with {cv}-fold cross-validation...")
    scoring = {"roc_auc": "roc_auc", "pr_auc": "average_precision",
               "f1": "f1", "recall": "recall", "precision": "precision"}
    rows = []
    for name, (est, _) in models.items():
        res = cross_validate(make_pipeline(pre, est), X_tr, y_tr, cv=skf, scoring=scoring)
        row = {"model": name}
        row.update({k: float(np.mean(res[f"test_{k}"])) for k in scoring})
        rows.append(row)
        print(f"  {name:28s} ROC-AUC {row['roc_auc']:.3f}  PR-AUC {row['pr_auc']:.3f}  "
              f"F1 {row['f1']:.3f}  recall {row['recall']:.3f}")
    comparison = pd.DataFrame(rows).sort_values("roc_auc", ascending=False)
    comparison.to_csv(reports_dir / "model_comparison.csv", index=False)
    best_name = comparison[~comparison["model"].str.startswith("Baseline")].iloc[0]["model"]
    print(f"\nBest by ROC-AUC: {best_name}")

    # ---- 2. tune the winner ----
    est, space = models[best_name]
    pipe = make_pipeline(pre, est)
    best_params = {}
    if tune and space:
        print("Tuning hyper-parameters (randomized search)...")
        search = RandomizedSearchCV(pipe, space, n_iter=15, scoring="roc_auc", cv=skf,
                                    random_state=seed, n_jobs=1, refit=True)
        search.fit(X_tr, y_tr)
        pipe = search.best_estimator_
        best_params = {k.replace("model__", ""): (v if isinstance(v, (int, str, type(None)))
                                                  else float(v))
                       for k, v in search.best_params_.items()}
        print(f"  CV ROC-AUC after tuning: {search.best_score_:.3f}  params: {best_params}")
    else:
        pipe.fit(X_tr, y_tr)

    # ---- 3. choose the decision threshold using out-of-fold predictions ----
    oof = cross_val_predict(clone(pipe), X_tr, y_tr, cv=skf, method="predict_proba")[:, 1]
    thr_f1, thr_money, grid, f1s, vals = best_thresholds(y_tr, oof)
    print(f"Threshold: {thr_f1:.2f} (best F1)   {thr_money:.2f} (best business value)")

    # ---- 4. final evaluation on the untouched test set ----
    proba = pipe.predict_proba(X_te)[:, 1]
    m = metrics_at(y_te, proba, thr_f1)
    m_default = metrics_at(y_te, proba, 0.5)
    n = len(y_te)
    all_flag = business_value(y_te, np.ones(n, dtype=int))
    model_value = business_value(y_te, (proba >= thr_f1).astype(int))
    money_value = business_value(y_te, (proba >= thr_money).astype(int))
    metrics = {"model": best_name, "best_params": best_params, "n_test": int(n),
               "churn_rate_test": float(y_te.mean()), "at_f1_threshold": m,
               "at_0.5_threshold": m_default,
               "business": {"assumptions": {"retention_cost": config.RETENTION_COST,
                                            "churn_loss": config.CHURN_LOSS,
                                            "save_rate": config.SAVE_RATE},
                            "contact_nobody": 0.0, "contact_everyone": all_flag,
                            "model_at_f1_threshold": model_value,
                            "model_at_money_threshold": money_value,
                            "money_threshold": thr_money}}
    (reports_dir / "metrics.json").write_text(json.dumps(metrics, indent=2))
    print("\n=== Test set results (customers the model never saw) ===")
    print(f"ROC-AUC {m['roc_auc']:.3f} | PR-AUC {m['pr_auc']:.3f} | accuracy {m['accuracy']:.3f}")
    print(f"At threshold {thr_f1:.2f}: precision {m['precision']:.3f}  recall {m['recall']:.3f}  "
          f"F1 {m['f1']:.3f}")
    print(f"Business value on {n} test customers: model {model_value:,.0f} vs "
          f"contact everyone {all_flag:,.0f} vs do nothing 0")

    # ---- 5. plots ----
    fig, ax = plt.subplots(1, 2, figsize=(11, 4.5))
    RocCurveDisplay.from_predictions(y_te, proba, ax=ax[0], name=best_name)
    ax[0].plot([0, 1], [0, 1], "k--", alpha=0.4)
    ax[0].set_title("ROC curve")
    PrecisionRecallDisplay.from_predictions(y_te, proba, ax=ax[1], name=best_name)
    ax[1].set_title("Precision-recall curve")
    fig.tight_layout()
    fig.savefig(reports_dir / "roc_pr.png", dpi=130)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(4.8, 4.2))
    ConfusionMatrixDisplay.from_predictions(
        y_te, (proba >= thr_f1).astype(int), display_labels=["Stay", "Churn"],
        cmap="Blues", ax=ax, colorbar=False)
    ax.set_title(f"Confusion matrix (threshold {thr_f1:.2f})")
    fig.tight_layout()
    fig.savefig(reports_dir / "confusion_matrix.png", dpi=130)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(7, 3.5))
    comp = comparison.iloc[::-1]
    ax.barh(comp["model"], comp["roc_auc"], color="#3b82c4")
    ax.set_xlim(0.45, max(0.9, comp["roc_auc"].max() + 0.03))
    for i, v in enumerate(comp["roc_auc"]):
        ax.text(v + 0.003, i, f"{v:.3f}", va="center", fontsize=9)
    ax.set_xlabel("Cross-validated ROC-AUC")
    ax.set_title("Model comparison")
    fig.tight_layout()
    fig.savefig(reports_dir / "model_comparison.png", dpi=130)
    plt.close(fig)

    fig, ax = plt.subplots(1, 2, figsize=(11, 3.8))
    ax[0].plot(grid, f1s)
    ax[0].axvline(thr_f1, color="r", ls="--")
    ax[0].set(title="F1 vs threshold", xlabel="threshold", ylabel="F1")
    ax[1].plot(grid, vals)
    ax[1].axvline(thr_money, color="r", ls="--")
    ax[1].set(title="Business value vs threshold (training data)", xlabel="threshold",
              ylabel="expected saving")
    fig.tight_layout()
    fig.savefig(reports_dir / "threshold_tradeoff.png", dpi=130)
    plt.close(fig)

    print("\nComputing feature importance (permutation, on test set)...")
    imp = permutation_importance(pipe, X_te, y_te, scoring="roc_auc", n_repeats=5,
                                 random_state=seed, n_jobs=1)
    order = np.argsort(imp.importances_mean)[::-1][:12][::-1]
    fig, ax = plt.subplots(figsize=(7, 4.5))
    ax.barh([X_te.columns[i] for i in order], imp.importances_mean[order],
            xerr=imp.importances_std[order], color="#3b82c4")
    ax.set_xlabel("Drop in ROC-AUC when the feature is shuffled")
    ax.set_title("What drives churn predictions")
    fig.tight_layout()
    fig.savefig(reports_dir / "feature_importance.png", dpi=130)
    plt.close(fig)
    top = [X_te.columns[i] for i in np.argsort(imp.importances_mean)[::-1][:5]]
    print("Top drivers:", ", ".join(top))

    # ---- 6. save the model with everything the app needs ----
    X_raw_tr = X_raw.loc[X_tr.index]
    artifact = {
        "pipeline": pipe, "model_name": best_name, "best_params": best_params,
        "threshold": thr_f1, "threshold_savings": thr_money, "metrics": metrics,
        "raw_cols": list(X_raw.columns), "num_cols": num_cols, "cat_cols": cat_cols,
        "raw_defaults": _typical_values(X_raw_tr),
        "reference": _reference_distributions(X_raw_tr),
        "categories": {c: sorted(X_raw[c].astype(str).unique())
                       for c in X_raw.columns if not pd.api.types.is_numeric_dtype(X_raw[c])},
        "numeric_ranges": {c: (float(X_raw[c].min()), float(X_raw[c].max()))
                           for c in ("tenure", "MonthlyCharges") if c in X_raw.columns},
        "feature_importance": {X_te.columns[i]: float(imp.importances_mean[i])
                               for i in np.argsort(imp.importances_mean)[::-1]},
    }
    joblib.dump(artifact, models_dir / "churn_model.joblib")
    print(f"\nSaved model to {models_dir / 'churn_model.joblib'} and reports to {reports_dir}")
    return artifact


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default=None, help="CSV path (default: auto-detect in data/)")
    ap.add_argument("--no_tune", action="store_true", help="skip hyper-parameter search")
    ap.add_argument("--test_size", type=float, default=0.2)
    ap.add_argument("--cv", type=int, default=5)
    a = ap.parse_args()
    train(a.data, tune=not a.no_tune, test_size=a.test_size, cv=a.cv)
