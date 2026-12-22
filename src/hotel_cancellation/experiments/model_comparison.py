"""Etap 3 – porównanie modeli i walidacja krzyżowa.

Pięć klasyfikatorów z laboratoriów (Naive Bayes, KNN, SVM, drzewo decyzyjne, Random Forest) + baseline,
5-krotna stratyfikowana walidacja krzyżowa, ocena na zbiorze testowym, macierze pomyłek oraz wpływ
sposobu przygotowania danych (skalowanie, kodowanie, selekcja cech, PCA, usuwanie outlierów).
"""
from __future__ import annotations

import time

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from joblib import Parallel, delayed
from sklearn.base import clone
from sklearn.dummy import DummyClassifier
from sklearn.metrics import ConfusionMatrixDisplay

from hotel_cancellation.config import OUTLIER_COLS
from hotel_cancellation.data import DataCleaner, load_dataset
from hotel_cancellation.evaluation import SCORING, ClassificationMetrics, cv_evaluate, get_cv
from hotel_cancellation.experiments._common import save_table, section
from hotel_cancellation.models import ModelFactory
from hotel_cancellation.models.factory import positive_scores
from hotel_cancellation.preprocessing import CorrelationSelector, DataTransformer, MutualInfoSelector
from hotel_cancellation.visualization import (
    MODEL_COLORS,
    SEQ_CMAP,
    TEXT,
    savefig,
    set_style,
    suptitle,
)

MODELS = ["naive_bayes", "knn", "svm", "decision_tree", "random_forest"]

PREP_VARIANTS = {
    "bez skalowania": dict(scaler="none"),
    "StandardScaler": dict(scaler="standard"),
    "MinMaxScaler": dict(scaler="minmax"),
    "RobustScaler": dict(scaler="robust"),
    "PowerTransformer": dict(scaler="power"),
    "log1p + Standard": dict(scaler="log"),
    "Label Encoding": dict(encoding="label"),
    "selekcja: korelacja": dict(selector=CorrelationSelector(0.05)),
    "selekcja: MI": dict(selector=MutualInfoSelector(0.005)),
    "PCA (95% war.)": dict(pca=0.95),
    "usunięcie outlierów IQR": dict(remove_outliers=True),
}
PREP_MODELS = {"naive_bayes": {}, "knn": {}, "random_forest": {"n_estimators": 100}}


def compare_default_models(X_train, X_test, y_train, y_test) -> None:
    section("1–2. Modele z parametrami domyślnymi – walidacja krzyżowa (5-fold) i zbiór testowy")
    models = {"Baseline (Dummy)": DummyClassifier(strategy="most_frequent")}
    models |= {ModelFactory.display_name(m): ModelFactory.create_model(m) for m in MODELS}
    cv_rows, test_rows, fitted = [], [], {}
    for name, model in models.items():
        pipe = DataTransformer.make_pipeline(model)
        cv = cv_evaluate(pipe, X_train, y_train)
        t0 = time.perf_counter()
        pipe.fit(X_train, y_train)
        fit_s = time.perf_counter() - t0
        fitted[name] = pipe
        cv_rows.append({"model": name, **cv})
        test_rows.append({"model": name, **ClassificationMetrics.summary(
            y_test, pipe.predict(X_test), positive_scores(pipe, X_test)), "fit_time_s": fit_s})
        print(f"{name:20s} CV F1={cv['f1']:.4f}±{cv['f1_std']:.4f}  CV ROC AUC={cv['roc_auc']:.4f}")
    cv_df = pd.DataFrame(cv_rows).set_index("model")
    print("\nWalidacja krzyżowa:")
    save_table(cv_df, "03_cv_default")
    print("\nZbiór testowy:")
    save_table(pd.DataFrame(test_rows).set_index("model"), "03_test_default")

    models_ = [m for m in cv_df.index if m != "Baseline (Dummy)"]
    fig, ax = plt.subplots(figsize=(13, 4.8))
    w = 0.8 / len(models_)
    x = np.arange(len(SCORING))
    for i, m in enumerate(models_):
        ax.bar(x + i * w - 0.4 + w / 2, cv_df.loc[m, SCORING], w * 0.92,
               yerr=cv_df.loc[m, [f"{k}_std" for k in SCORING]], capsize=2, color=MODEL_COLORS[m], label=m,
               error_kw={"elinewidth": 0.8, "ecolor": TEXT})
    ax.set_xticks(x, SCORING)
    ax.set(ylim=(0.3, 1.0), ylabel="średnia z 5 foldów ± odch. std.",
           title="Porównanie modeli – walidacja krzyżowa (parametry domyślne)")
    ax.legend(ncols=5, loc="upper center", bbox_to_anchor=(0.5, -0.08))
    ax.grid(axis="x", visible=False)
    savefig(fig, "03_cv_comparison")

    fig, axes = plt.subplots(2, 3, figsize=(13, 8))
    for ax, (name, pipe) in zip(axes.flat, fitted.items()):
        ConfusionMatrixDisplay.from_estimator(pipe, X_test, y_test, ax=ax, cmap=SEQ_CMAP, colorbar=False,
                                              display_labels=["nieanul.", "anul."], values_format=",")
        ax.set_title(name)
        ax.grid(False)
    suptitle(fig, "Macierze pomyłek – zbiór testowy (parametry domyślne)")
    savefig(fig, "03_confusion_matrices")


def _cv_without_outliers(pipe, X, y) -> dict:
    """Walidacja krzyżowa, w której outliery (IQR) są usuwane wyłącznie z foldu uczącego."""
    def one_fold(tr, va):
        Xtr, ytr = X.iloc[tr], y.iloc[tr]
        keep = ~DataCleaner.outlier_mask(Xtr, OUTLIER_COLS)
        model = clone(pipe).fit(Xtr[keep], ytr[keep])
        Xva, yva = X.iloc[va], y.iloc[va]
        return ClassificationMetrics.summary(yva, model.predict(Xva), positive_scores(model, Xva))
    res = pd.DataFrame(Parallel(n_jobs=-1)(delayed(one_fold)(tr, va) for tr, va in get_cv().split(X, y)))
    return {"f1": res["f1"].mean(), "roc_auc": res["roc_auc"].mean()}


def preprocessing_impact(X_train, y_train) -> None:
    section("3. Wpływ przygotowania danych na jakość modeli (5-fold CV)")
    removed = DataCleaner.outlier_mask(X_train, OUTLIER_COLS).mean()
    print(f"IQR ({', '.join(OUTLIER_COLS)}) oznacza jako outliery {removed:.1%} zbioru uczącego")
    rows = []
    for mname, params in PREP_MODELS.items():
        for vname, variant in PREP_VARIANTS.items():
            v = dict(variant)
            remove = v.pop("remove_outliers", False)
            pipe = DataTransformer.make_pipeline(ModelFactory.create_model(mname, params), **v)
            res = (_cv_without_outliers(pipe, X_train, y_train) if remove
                   else cv_evaluate(pipe, X_train, y_train, scoring=["f1", "roc_auc"]))
            rows.append({"model": ModelFactory.display_name(mname), "wariant": vname,
                         "f1": res["f1"], "roc_auc": res["roc_auc"]})
            print(f"{ModelFactory.display_name(mname):15s} {vname:25s} F1={res['f1']:.4f} "
                  f"ROC AUC={res['roc_auc']:.4f}")
    prep_df = pd.DataFrame(rows)
    save_table(prep_df, "03_preprocessing_comparison", index=False, show=False)

    fig, axes = plt.subplots(2, 1, figsize=(14, 6.5))
    for ax, metric in zip(axes, ["roc_auc", "f1"]):
        pivot = prep_df.pivot(index="model", columns="wariant", values=metric)[list(PREP_VARIANTS)]
        sns.heatmap(pivot, annot=True, fmt=".3f", cmap=SEQ_CMAP, cbar=False, linewidths=2,
                    linecolor="white", ax=ax, annot_kws={"size": 9})
        ax.set(title=f"CV {metric.upper()} – wpływ przygotowania danych", xlabel="", ylabel="")
        ax.tick_params(axis="x", rotation=25)
        ax.grid(False)
    axes[0].set_xticklabels([])
    savefig(fig, "03_preprocessing_heatmap")


def run() -> None:
    set_style()
    X_train, X_test, y_train, y_test = load_dataset()
    compare_default_models(X_train, X_test, y_train, y_test)
    preprocessing_impact(X_train, y_train)
