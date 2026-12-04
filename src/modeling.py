"""Preprocessing, candidate models, metrics and business value."""
import numpy as np
from scipy.stats import loguniform
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, average_precision_score, f1_score,
                             precision_score, recall_score, roc_auc_score)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from config import CHURN_LOSS, RETENTION_COST, SAVE_RATE


def build_preprocessor(num_cols, cat_cols):
    num = Pipeline([("imp", SimpleImputer(strategy="median")), ("sc", StandardScaler())])
    cat = Pipeline([("imp", SimpleImputer(strategy="most_frequent")),
                    ("oh", OneHotEncoder(handle_unknown="ignore", sparse_output=False))])
    return ColumnTransformer([("num", num, num_cols), ("cat", cat, cat_cols)])


def candidate_models(y_train, seed=42):
    """name -> (estimator, hyper-parameter search space). Class imbalance is handled
    with class weights, so no extra libraries are needed."""
    pos = max(int(np.sum(y_train)), 1)
    neg = len(y_train) - pos
    models = {
        "Baseline (always 'stay')": (DummyClassifier(strategy="prior"), {}),
        "Logistic Regression": (
            LogisticRegression(max_iter=3000, class_weight="balanced"),
            {"model__C": loguniform(1e-2, 1e1)}),
        "Random Forest": (
            RandomForestClassifier(n_estimators=300, min_samples_leaf=3, random_state=seed,
                                   class_weight="balanced_subsample", n_jobs=-1),
            {"model__n_estimators": [200, 400], "model__max_depth": [None, 6, 10, 16],
             "model__min_samples_leaf": [1, 3, 5, 10], "model__max_features": ["sqrt", 0.5]}),
        "Hist Gradient Boosting": (
            HistGradientBoostingClassifier(class_weight="balanced", early_stopping=False,
                                           random_state=seed),
            {"model__learning_rate": loguniform(0.02, 0.2), "model__max_iter": [100, 200, 300],
             "model__max_leaf_nodes": [8, 15, 31], "model__min_samples_leaf": [20, 40, 80],
             "model__l2_regularization": loguniform(1e-3, 10)}),
    }
    try:  # optional
        from xgboost import XGBClassifier
        models["XGBoost"] = (
            XGBClassifier(n_estimators=300, learning_rate=0.05, max_depth=4, subsample=0.8,
                          colsample_bytree=0.8, scale_pos_weight=neg / pos,
                          eval_metric="logloss", random_state=seed, n_jobs=-1),
            {"model__max_depth": [3, 4, 5, 6], "model__learning_rate": loguniform(0.02, 0.2),
             "model__n_estimators": [200, 300, 500], "model__min_child_weight": [1, 3, 5]})
    except Exception:
        pass
    return models


def make_pipeline(pre, model):
    return Pipeline([("pre", pre), ("model", model)])


def metrics_at(y, proba, thr):
    pred = (proba >= thr).astype(int)
    return {"threshold": float(thr),
            "accuracy": float(accuracy_score(y, pred)),
            "precision": float(precision_score(y, pred, zero_division=0)),
            "recall": float(recall_score(y, pred, zero_division=0)),
            "f1": float(f1_score(y, pred, zero_division=0)),
            "roc_auc": float(roc_auc_score(y, proba)),
            "pr_auc": float(average_precision_score(y, proba))}


def business_value(y, pred):
    """Expected money saved by sending a retention offer to everyone flagged."""
    y, pred = np.asarray(y), np.asarray(pred)
    tp = int(((pred == 1) & (y == 1)).sum())
    flagged = int((pred == 1).sum())
    return float(tp * SAVE_RATE * CHURN_LOSS - flagged * RETENTION_COST)


def best_thresholds(y, proba):
    """Return (threshold with best F1, threshold with best business value) + the curves."""
    grid = np.round(np.arange(0.05, 0.96, 0.01), 2)
    f1s = np.array([f1_score(y, (proba >= t).astype(int), zero_division=0) for t in grid])
    vals = np.array([business_value(y, (proba >= t).astype(int)) for t in grid])
    return float(grid[f1s.argmax()]), float(grid[vals.argmax()]), grid, f1s, vals
