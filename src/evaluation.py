"""Metryki i walidacja krzyżowa."""
import numpy as np
import pandas as pd
from sklearn.metrics import (accuracy_score, average_precision_score, f1_score,
                             precision_score, recall_score, roc_auc_score)
from sklearn.model_selection import StratifiedKFold, cross_validate

from src.config import CV_FOLDS, RANDOM_STATE

SCORING = ["accuracy", "precision", "recall", "f1", "roc_auc"]


def get_cv(n_splits: int = CV_FOLDS) -> StratifiedKFold:
    return StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=RANDOM_STATE)


def classification_metrics(y_true, y_pred, y_proba=None) -> dict:
    m = {
        "accuracy": accuracy_score(y_true, y_pred),
        "precision": precision_score(y_true, y_pred, zero_division=0),
        "recall": recall_score(y_true, y_pred),
        "f1": f1_score(y_true, y_pred),
    }
    if y_proba is not None:
        m["roc_auc"] = roc_auc_score(y_true, y_proba)
        m["pr_auc"] = average_precision_score(y_true, y_proba)
    return m


def cv_evaluate(pipe, X, y, scoring=SCORING, n_splits: int = CV_FOLDS, n_jobs: int = -1) -> dict:
    """Walidacja krzyżowa -> średnia i odchylenie każdej metryki."""
    res = cross_validate(pipe, X, y, cv=get_cv(n_splits), scoring=scoring, n_jobs=n_jobs,
                         error_score="raise")
    out = {}
    for s in scoring:
        out[s] = res[f"test_{s}"].mean()
        out[f"{s}_std"] = res[f"test_{s}"].std()
    out["fit_time_s"] = res["fit_time"].mean()
    return out


def evaluate_on_test(model, X_test, y_test, threshold: float = 0.5) -> dict:
    proba = model.predict_proba(X_test)[:, 1]
    return classification_metrics(y_test, (proba >= threshold).astype(int), proba)


def threshold_table(y_true, y_proba, thresholds=None) -> pd.DataFrame:
    """Precision / recall / F1 / accuracy w funkcji progu decyzyjnego."""
    if thresholds is None:
        thresholds = np.round(np.arange(0.05, 0.96, 0.01), 2)
    rows = []
    for t in thresholds:
        pred = (y_proba >= t).astype(int)
        rows.append({"threshold": t, **classification_metrics(y_true, pred)})
    return pd.DataFrame(rows)
