"""Etap 2 – przygotowanie danych.

Czyszczenie (duplikaty, leakage, rekordy niemożliwe, braki), inżynieria cech, zapis danych do
data/processed, podział train/test, pipeline przetwarzania, selekcja cech (korelacja, informacja
wzajemna), PCA oraz eksperyment: wpływ duplikatów na ocenę modelu.
"""
from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from hotel_cancellation.config import DATA_PROCESSED, RANDOM_STATE, TARGET, ensure_dirs
from hotel_cancellation.data import DataCleaner, add_features, load_dataset, load_raw, split_xy
from hotel_cancellation.evaluation import cv_evaluate
from hotel_cancellation.experiments._common import save_table, section
from hotel_cancellation.models import ModelFactory
from hotel_cancellation.preprocessing import CorrelationSelector, DataTransformer, MutualInfoSelector
from hotel_cancellation.visualization import (
    CLASS_COLORS,
    CLASS_LABELS,
    PALETTE,
    TEXT,
    TEXT_2,
    savefig,
    set_style,
)


def clean_and_save() -> pd.DataFrame:
    section("1. Czyszczenie danych")
    df, log = DataCleaner.clean(load_raw())
    save_table(log, "02_cleaning_log", index=False)
    print(f"Odsetek anulowań po czyszczeniu: {df[TARGET].mean():.3f}")

    section("2. Inżynieria cech")
    df = add_features(df)
    print(df[["total_nights", "total_guests", "has_kids", "has_agent", "has_company"]].describe().T.round(2))
    ensure_dirs()
    df.to_csv(DATA_PROCESSED, index=False)
    print(f"Zapisano oczyszczone dane: {DATA_PROCESSED.relative_to(DATA_PROCESSED.parents[2])} "
          f"({len(df):,} wierszy, {df.shape[1]} kolumn)")
    return df


def split_and_preprocess():
    section("3. Podział train / test (80/20, stratyfikowany)")
    X_train, X_test, y_train, y_test = load_dataset()
    save_table(pd.DataFrame({"zbiór": ["train", "test"], "obserwacje": [len(X_train), len(X_test)],
                             "% anulowanych": [y_train.mean() * 100, y_test.mean() * 100]}),
               "02_split", index=False)

    section("4. Pipeline przetwarzania")
    prep = DataTransformer.build_preprocessor("standard", "onehot")
    Xt = prep.fit_transform(X_train)
    names = prep.get_feature_names_out()
    label_dim = DataTransformer.build_preprocessor("standard", "label").fit_transform(X_train).shape[1]
    print(f"{X_train.shape[1]} kolumn wejściowych -> One-Hot: {Xt.shape[1]} cech, Label Encoding: {label_dim} cech")
    return Xt, names, y_train


def feature_selection(Xt, names, y_train) -> None:
    section("5. Selekcja cech – korelacja i informacja wzajemna")
    corr = CorrelationSelector(threshold=0.05).fit(Xt, y_train)
    mi = MutualInfoSelector(threshold=0.005).fit(Xt, y_train)
    scores = pd.DataFrame({"cecha": names, "|r|": corr.scores_, "MI": mi.scores_,
                           "wybrana_korelacja": corr.support_, "wybrana_MI": mi.support_})
    save_table(scores.sort_values("MI", ascending=False), "02_feature_scores", index=False, show=False)
    print(f"Korelacja |r| > 0.05: {corr.support_.sum()} z {len(names)} cech; "
          f"MI > 0.005: {mi.support_.sum()} z {len(names)} cech; "
          f"wspólne: {(corr.support_ & mi.support_).sum()}")

    fig, axes = plt.subplots(1, 2, figsize=(14, 6.5))
    for ax, col, color, thr, title in [(axes[0], "|r|", PALETTE[0], 0.05, "|korelacja| z targetem"),
                                       (axes[1], "MI", PALETTE[2], 0.005, "informacja wzajemna")]:
        top = scores.nlargest(20, col).iloc[::-1]
        ax.barh(top["cecha"], top[col], color=color, height=0.65)
        ax.axvline(thr, color=TEXT_2, ls="--", lw=1)
        ax.set_title(f"Top 20 cech – {title} (linia = próg)")
        ax.grid(axis="y", visible=False)
    savefig(fig, "02_feature_selection")


def pca_analysis(Xt, y_train) -> None:
    section("6. Redukcja wymiarowości – PCA")
    pca = DataTransformer.pca(None).fit(Xt)
    cum = np.cumsum(pca.explained_variance_ratio_)
    thresholds = {t: int(np.searchsorted(cum, t) + 1) for t in (0.80, 0.90, 0.95, 0.99)}
    save_table(pd.Series(thresholds, name="liczba_komponentów").rename_axis("wyjaśniona_wariancja"),
               "02_pca_components")

    fig, axes = plt.subplots(1, 2, figsize=(14, 4.8))
    ax = axes[0]
    ax.plot(np.arange(1, len(cum) + 1), cum * 100, color=PALETTE[0])
    for t, k in thresholds.items():
        ax.axhline(t * 100, color=TEXT_2, lw=0.8, ls=":")
        ax.plot(k, t * 100, "o", color=PALETTE[0], ms=6)
        ax.annotate(f"{t:.0%} → {k} komp.", (k, t * 100), xytext=(8, -12), textcoords="offset points",
                    fontsize=9, color=TEXT)
    ax.set(xlabel="liczba komponentów", ylabel="skumulowana wyjaśniona wariancja [%]",
           title=f"PCA – wyjaśniona wariancja ({Xt.shape[1]} cech wejściowych)")
    idx = np.random.default_rng(RANDOM_STATE).choice(len(Xt), 6000, replace=False)
    Z = pca.transform(Xt[idx])[:, :2]
    yy = y_train.values[idx]
    for c in (0, 1):
        axes[1].scatter(Z[yy == c, 0], Z[yy == c, 1], s=6, alpha=0.45, color=CLASS_COLORS[c],
                        label=CLASS_LABELS[c], edgecolors="none")
    axes[1].set(xlabel=f"PC1 ({pca.explained_variance_ratio_[0]:.1%})",
                ylabel=f"PC2 ({pca.explained_variance_ratio_[1]:.1%})",
                title="Rzut na dwie pierwsze składowe (próba 6 tys.)")
    axes[1].legend(markerscale=3)
    savefig(fig, "02_pca")


def duplicates_experiment() -> None:
    section("7. Eksperyment: wpływ duplikatów na wynik walidacji krzyżowej (Random Forest)")
    rows = []
    for drop in (False, True):
        X, y = split_xy(add_features(DataCleaner.clean(load_raw(), drop_duplicates=drop)[0]))
        pipe = DataTransformer.make_pipeline(ModelFactory.create_model("random_forest", {"n_estimators": 100}))
        res = cv_evaluate(pipe, X, y, scoring=["accuracy", "f1", "roc_auc"])
        rows.append({"dane": "bez duplikatów" if drop else "z duplikatami", "n": len(X),
                     "% anulowanych": y.mean() * 100,
                     **{k: res[k] for k in ("accuracy", "f1", "roc_auc")}})
    save_table(pd.DataFrame(rows), "02_duplicates_experiment", index=False)


def run() -> None:
    set_style()
    clean_and_save()
    Xt, names, y_train = split_and_preprocess()
    feature_selection(Xt, names, y_train)
    pca_analysis(Xt, y_train)
    duplicates_experiment()
