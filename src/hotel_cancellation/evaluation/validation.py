"""Walidacja krzyżowa (laboratorium: podstawowe mechanizmy uczenia maszynowego)."""
from __future__ import annotations

from sklearn.model_selection import StratifiedKFold, cross_validate

from hotel_cancellation.config import CV_FOLDS, RANDOM_STATE

SCORING = ["accuracy", "precision", "recall", "f1", "roc_auc"]


def get_cv(n_splits: int = CV_FOLDS) -> StratifiedKFold:
    """Stratyfikowany k-fold z tasowaniem (dane źródłowe są posortowane wg hotelu i daty)."""
    return StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=RANDOM_STATE)


def cv_evaluate(model, X, y, scoring=SCORING, n_splits: int = CV_FOLDS, n_jobs: int = -1) -> dict:
    """Średnia i odchylenie standardowe każdej metryki z k-krotnej walidacji krzyżowej."""
    res = cross_validate(model, X, y, cv=get_cv(n_splits), scoring=scoring, n_jobs=n_jobs,
                         error_score="raise")
    out = {}
    for s in scoring:
        out[s] = res[f"test_{s}"].mean()
        out[f"{s}_std"] = res[f"test_{s}"].std()
    out["fit_time_s"] = res["fit_time"].mean()
    return out
