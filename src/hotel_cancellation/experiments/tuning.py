"""Etap 4 – strojenie hiperparametrów (GridSearchCV / RandomizedSearchCV) i porównanie przed / po.

Kryterium wyboru: ROC AUC (nie zależy od progu decyzyjnego). Porównanie przed / po na tej samej
5-krotnej walidacji krzyżowej co w etapie 3.
"""
from __future__ import annotations

import json
import time

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.model_selection import GridSearchCV, RandomizedSearchCV

from hotel_cancellation.config import RANDOM_STATE, TABLES
from hotel_cancellation.data import load_dataset
from hotel_cancellation.evaluation import SCORING, ClassificationMetrics, cv_evaluate, get_cv
from hotel_cancellation.experiments._common import save_table, section
from hotel_cancellation.models import ModelFactory
from hotel_cancellation.models.factory import positive_scores
from hotel_cancellation.preprocessing import DataTransformer
from hotel_cancellation.visualization import NEUTRAL, PALETTE, TEXT, savefig, set_style, suptitle

# (model, metoda, przestrzeń parametrów, dodatkowe argumenty wyszukiwania)
SEARCHES = {
    "naive_bayes": ("grid", {"var_smoothing": np.logspace(-12, -1, 12)}, {"cv": 5}),
    "knn": ("random", {"n_neighbors": list(range(3, 52, 2)), "weights": ["uniform", "distance"],
                       "p": [1, 2]}, {"cv": 3, "n_iter": 12}),
    "svm": ("grid", {"C": [0.1, 1, 10], "kernel": ["linear", "rbf"]}, {"cv": 3}),
    "decision_tree": ("grid", {"max_depth": [None, 5, 10, 15, 20], "min_samples_split": [2, 5, 10],
                               "min_samples_leaf": [1, 5, 20], "criterion": ["gini", "entropy"]},
                      {"cv": 5}),
    "random_forest": ("random", {"n_estimators": [200, 300, 500], "max_depth": [None, 15, 25, 35],
                                 "min_samples_split": [2, 5, 10], "min_samples_leaf": [1, 2, 4],
                                 "max_features": ["sqrt", "log2", 0.2],
                                 "class_weight": [None, "balanced", "balanced_subsample"]},
                      {"cv": 3, "n_iter": 20}),
}


def _prefix(name: str, params: dict) -> dict:
    """Nazwy parametrów w Pipeline: model__<param> (dla SVM: model__estimator__<param>)."""
    p = "model__estimator__" if name == "svm" else "model__"
    return {p + k: v for k, v in params.items()}


def _unprefix(params: dict) -> dict:
    return {k.split("__")[-1]: (v.item() if hasattr(v, "item") else v) for k, v in params.items()}


def run() -> None:
    set_style()
    X_train, X_test, y_train, y_test = load_dataset()
    cv_before = pd.read_csv(TABLES / "03_cv_default.csv", index_col="model")
    test_before = pd.read_csv(TABLES / "03_test_default.csv", index_col="model")

    section("1. Strojenie modeli")
    rows, best_params = [], {}
    for name, (method, space, kwargs) in SEARCHES.items():
        display = ModelFactory.display_name(name)
        base = DataTransformer.make_pipeline(ModelFactory.create_model(name))
        kw = {**kwargs, "cv": get_cv(kwargs["cv"])}
        search = (GridSearchCV(base, _prefix(name, space), scoring=SCORING, refit="roc_auc", n_jobs=-1, **kw)
                  if method == "grid" else
                  RandomizedSearchCV(base, _prefix(name, space), scoring=SCORING, refit="roc_auc", n_jobs=-1,
                                     random_state=RANDOM_STATE, **kw))
        t0 = time.perf_counter()
        search.fit(X_train, y_train)
        elapsed = time.perf_counter() - t0
        best_params[name] = _unprefix(search.best_params_)
        results = pd.DataFrame(search.cv_results_).sort_values("rank_test_roc_auc")
        cols = [c for c in results if c.startswith("param_")] + [f"mean_test_{s}" for s in SCORING]
        save_table(results[cols].head(15), f"04_search_{name}", index=False, show=False)

        tuned = clone(base).set_params(**search.best_params_)
        cv_after = cv_evaluate(tuned, X_train, y_train)
        tuned.fit(X_train, y_train)
        test_after = ClassificationMetrics.summary(y_test, tuned.predict(X_test), positive_scores(tuned, X_test))
        for stage, cvr, tst in [("przed", cv_before.loc[display], test_before.loc[display]),
                                ("po", cv_after, test_after)]:
            rows.append({"model": display, "etap": stage, **{f"cv_{k}": cvr[k] for k in SCORING},
                         **{f"test_{k}": tst[k] for k in SCORING}})
        n = len(results)
        print(f"{display}: {'GridSearchCV' if method == 'grid' else 'RandomizedSearchCV'} ({n} kombinacji, "
              f"{elapsed:.0f} s) -> {best_params[name]}")
        print(f"   CV ROC AUC {cv_before.loc[display, 'roc_auc']:.4f} -> {cv_after['roc_auc']:.4f}   "
              f"CV F1 {cv_before.loc[display, 'f1']:.4f} -> {cv_after['f1']:.4f}")

    tuning = pd.DataFrame(rows)
    save_table(tuning, "04_tuning_before_after", index=False, show=False)
    with open(TABLES / "04_best_params.json", "w") as f:
        json.dump(best_params, f, indent=2, default=str)

    section("2. Przed vs po optymalizacji")
    fig, axes = plt.subplots(1, 3, figsize=(16, 4.4))
    for ax, metric in zip(axes, ["cv_roc_auc", "cv_f1", "cv_recall"]):
        pv = tuning.pivot(index="model", columns="etap", values=metric)[["przed", "po"]]
        x = np.arange(len(pv))
        ax.bar(x - 0.2, pv["przed"], 0.38, color=NEUTRAL, label="przed (domyślne)")
        ax.bar(x + 0.2, pv["po"], 0.38, color=PALETTE[0], label="po strojeniu")
        for i, (a, b) in enumerate(zip(pv["przed"], pv["po"])):
            ax.text(i + 0.2, b + 0.005, f"{b:.3f}\n({b - a:+.3f})", ha="center", fontsize=8, color=TEXT)
        ax.set_xticks(x, pv.index, fontsize=8, rotation=15)
        ax.set_ylim(max(0, pv.values.min() - 0.1), min(1.0, pv.values.max() + 0.07))
        ax.set_title(metric.replace("cv_", "CV ").upper())
        ax.grid(axis="x", visible=False)
    axes[0].legend(loc="lower left")
    suptitle(fig, "Strojenie hiperparametrów – walidacja krzyżowa (5-fold) przed i po")
    savefig(fig, "04_tuning_before_after")
    print(tuning.pivot(index="model", columns="etap", values="cv_roc_auc")[["przed", "po"]].round(4))
