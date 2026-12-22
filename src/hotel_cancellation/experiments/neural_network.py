"""Etap 5 – sieć neuronowa MLP (PyTorch).

Architektura: wejście = cechy po One-Hot Encoding i standaryzacji -> warstwy Linear + aktywacja
(+ Dropout) -> Linear z 2 wyjściami (logity), CrossEntropyLoss, optymalizator Adam.

Dobór parametrów na zbiorze walidacyjnym (20% zbioru uczącego): liczba epok (krzywe uczenia),
architektura, funkcja aktywacji, learning rate, dropout, batch size – krok po kroku, wg ROC AUC.
Następnie porównanie przed / po (5-fold CV) i z modelami klasycznymi.
"""
from __future__ import annotations

import json
import time

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from sklearn.model_selection import train_test_split

from hotel_cancellation.config import RANDOM_STATE, TABLES, VAL_SIZE
from hotel_cancellation.data import load_dataset
from hotel_cancellation.evaluation import SCORING, ClassificationMetrics, cv_evaluate
from hotel_cancellation.experiments._common import save_table, section
from hotel_cancellation.models import TorchMLPClassifier
from hotel_cancellation.preprocessing import DataTransformer
from hotel_cancellation.visualization import (
    MODEL_COLORS,
    NEUTRAL,
    PALETTE,
    TEXT,
    savefig,
    set_style,
)

# Konfiguracja wyjściowa – jak w przykładzie z laboratorium (MLP [64, 32], ReLU, Adam lr=1e-3, batch 256, 3 epoki)
BASELINE = dict(hidden_layers=(64, 32), activation="relu", dropout=0.0, learning_rate=1e-3,
                batch_size=256, epochs=3, random_state=RANDOM_STATE)
MAX_EPOCHS = 60
SWEEPS = [
    ("hidden_layers", [(16,), (64,), (128,), (64, 32), (128, 64), (256, 128), (256, 128, 64)]),
    ("activation", ["relu", "tanh", "sigmoid"]),
    ("learning_rate", [1e-4, 3e-4, 1e-3, 3e-3, 1e-2]),
    ("dropout", [0.0, 0.1, 0.25, 0.5]),
    ("batch_size", [64, 256, 1024]),
]


def _fit_eval(params, A_tr, y_tr, A_val, y_val) -> dict:
    t0 = time.perf_counter()
    clf = TorchMLPClassifier(**params).fit(A_tr, y_tr, X_val=A_val, y_val=y_val)
    elapsed = time.perf_counter() - t0
    p_val, p_tr = clf.predict_proba(A_val)[:, 1], clf.predict_proba(A_tr)[:, 1]
    m = ClassificationMetrics.summary(y_val, (p_val >= 0.5).astype(int), p_val)
    return {**m, "train_roc_auc": ClassificationMetrics.roc_auc_score(y_tr, p_tr), "time_s": elapsed,
            "train_loss": clf.history_["train_loss"], "val_loss": clf.history_["val_loss"]}


def _plot_sweeps(sweeps: dict[str, pd.DataFrame]) -> None:
    fig, axes = plt.subplots(2, 3, figsize=(15, 8.4))
    for ax, (param, df) in zip(axes.flat, sweeps.items()):
        x = np.arange(len(df))
        ax.plot(x, df["train_roc_auc"], "o--", color=NEUTRAL, ms=6, label="ROC AUC (zbiór uczący)")
        ax.plot(x, df["roc_auc"], "o-", color=PALETTE[0], ms=7, label="ROC AUC (walidacja)")
        ax.plot(x, df["f1"], "s-", color=PALETTE[1], ms=7, label="F1 (walidacja)")
        best = df["roc_auc"].idxmax()
        ax.plot(best, df.loc[best, "roc_auc"], "o", ms=13, mfc="none", mec=TEXT, mew=1.5,
                label="wybrana wartość")
        ax.set_xticks(x, df["wartość"], rotation=30 if param == "hidden_layers" else 0, fontsize=8)
        ax.set_title(param)
        ax.grid(axis="x", visible=False)
    for ax in axes.flat[len(sweeps):]:
        ax.set_visible(False)
    handles, labels = axes.flat[0].get_legend_handles_labels()
    fig.suptitle("MLP – wpływ parametrów (zbiór walidacyjny)", x=0.01, ha="left", y=0.995,
                 fontsize=13, fontweight="bold")
    fig.legend(handles, labels, loc="upper left", bbox_to_anchor=(0.01, 0.965), ncols=4, fontsize=9)
    fig.tight_layout(rect=(0, 0, 1, 0.955))
    savefig(fig, "05_mlp_parameter_sweeps", tight=False)


def run() -> None:
    set_style()
    X_train, X_test, y_train, y_test = load_dataset()
    X_tr, X_val, y_tr, y_val = train_test_split(X_train, y_train, test_size=VAL_SIZE, stratify=y_train,
                                                random_state=RANDOM_STATE)
    prep = DataTransformer.build_preprocessor("standard", "onehot").fit(X_tr)
    A_tr, A_val = prep.transform(X_tr), prep.transform(X_val)
    print(f"Wejście sieci: {A_tr.shape[1]} cech; uczący {len(A_tr):,}, walidacyjny {len(A_val):,}")
    data = (A_tr, y_tr.values, A_val, y_val.values)

    section("1. Liczba epok – krzywe uczenia")
    long = _fit_eval({**BASELINE, "epochs": MAX_EPOCHS}, *data)
    best_epochs = int(np.argmin(long["val_loss"]) + 1)
    print(f"Min. straty walidacyjnej po {best_epochs} epokach "
          f"(train {long['train_loss'][best_epochs - 1]:.4f}, val {min(long['val_loss']):.4f}); "
          f"po {MAX_EPOCHS} epokach: train {long['train_loss'][-1]:.4f}, val {long['val_loss'][-1]:.4f}")
    params = {**BASELINE, "epochs": best_epochs}

    section("2. Wpływ parametrów sieci (dobór krok po kroku wg ROC AUC na walidacji)")
    sweeps = {}
    for param, values in SWEEPS:
        configs = [{**params, param: v} for v in values]
        results = Parallel(n_jobs=min(len(configs), 8))(delayed(_fit_eval)(c, *data) for c in configs)
        df = pd.DataFrame([{"parametr": param, "wartość": str(v), **r} for v, r in zip(values, results)])
        params[param] = values[int(df["roc_auc"].idxmax())]
        sweeps[param] = df
        print(df.drop(columns=["parametr", "train_loss", "val_loss"]).round(4).to_string(index=False))
        print(f"→ {param} = {params[param]}\n")
    sweep_df = pd.concat(sweeps.values(), ignore_index=True)
    save_table(sweep_df.drop(columns=["train_loss", "val_loss"]), "05_mlp_sweeps", index=False, show=False)
    _plot_sweeps(sweeps)

    final_curve = _fit_eval({**params, "epochs": MAX_EPOCHS}, *data)
    fig, axes = plt.subplots(1, 2, figsize=(14, 4.4))
    for ax, (title, res, chosen) in zip(axes, [("konfiguracja wyjściowa [64, 32]", long, best_epochs),
                                               (f"konfiguracja końcowa {list(params['hidden_layers'])}",
                                                final_curve, params["epochs"])]):
        ep = np.arange(1, MAX_EPOCHS + 1)
        ax.plot(ep, res["train_loss"], color=PALETTE[0], label="strata – zbiór uczący")
        ax.plot(ep, res["val_loss"], color=PALETTE[1], label="strata – walidacja")
        ax.axvline(chosen, color=TEXT, ls=":", lw=1)
        ax.text(chosen + 0.5, ax.get_ylim()[1], f" wybrane: {chosen} epok", va="top", fontsize=8, color=TEXT)
        ax.set(xlabel="epoka", ylabel="entropia krzyżowa", title=f"Krzywe uczenia – {title}")
        ax.legend()
    savefig(fig, "05_mlp_learning_curves")
    params["hidden_layers"] = list(params["hidden_layers"])
    print("Parametry końcowe:", params)
    with open(TABLES / "05_mlp_params.json", "w") as f:
        json.dump(params, f, indent=2)

    section("3. MLP przed / po – walidacja krzyżowa (5-fold) i zbiór testowy")
    rows = []
    for stage, p in [("przed", BASELINE), ("po", params)]:
        pipe = DataTransformer.make_pipeline(TorchMLPClassifier(**p))
        cvr = cv_evaluate(pipe, X_train, y_train, n_jobs=5)
        pipe.fit(X_train, y_train)
        score = pipe.predict_proba(X_test)[:, 1]
        tst = ClassificationMetrics.summary(y_test, (score >= 0.5).astype(int), score)
        rows.append({"model": "MLP (PyTorch)", "etap": stage, **{f"cv_{k}": cvr[k] for k in SCORING},
                     **{f"test_{k}": tst[k] for k in SCORING}, "fit_time_s": cvr["fit_time_s"]})
    mlp_df = pd.DataFrame(rows)
    save_table(mlp_df, "05_mlp_before_after", index=False)

    section("4. MLP vs modele klasyczne (po strojeniu, 5-fold CV)")
    classic = pd.read_csv(TABLES / "04_tuning_before_after.csv").query("etap == 'po'")
    comp = pd.concat([classic, mlp_df.query("etap == 'po'")]).set_index("model")[
        [f"cv_{k}" for k in SCORING]].sort_values("cv_roc_auc", ascending=False)
    save_table(comp, "05_mlp_vs_classic")

    fig, ax = plt.subplots(figsize=(12, 4.5))
    x = np.arange(len(SCORING))
    w = 0.8 / len(comp)
    for i, (m, r) in enumerate(comp.iterrows()):
        ax.bar(x + i * w - 0.4 + w / 2, r.values, w * 0.92, color=MODEL_COLORS[m], label=m)
    ax.set_xticks(x, SCORING)
    ax.set(ylim=(0.3, 1.0), title="Sieć neuronowa vs modele klasyczne – 5-fold CV (po strojeniu)")
    ax.legend(ncols=6, loc="upper center", bbox_to_anchor=(0.5, -0.08))
    ax.grid(axis="x", visible=False)
    savefig(fig, "05_mlp_vs_classic")
