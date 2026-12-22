"""Etap 6 – zaawansowana analiza wyników.

Finalne modele (po strojeniu) na zbiorze testowym, krzywe ROC i Precision-Recall, wybór progu
decyzyjnego (min. odległość do punktu idealnego, statystyka Youdena), analiza błędów, ważność cech
(Random Forest), walidacja czasowa i zapis najlepszego modelu.
"""
from __future__ import annotations

import json
import time

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.dummy import DummyClassifier
from sklearn.metrics import ConfusionMatrixDisplay, precision_recall_curve, roc_curve
from sklearn.model_selection import train_test_split

from hotel_cancellation.config import CAT_COLS, MODELS, NUM_COLS, RANDOM_STATE, TABLES, TARGET, VAL_SIZE
from hotel_cancellation.data import load_clean, load_dataset, split_xy
from hotel_cancellation.evaluation import ClassificationMetrics, ThresholdDetermination
from hotel_cancellation.experiments._common import save_table, section
from hotel_cancellation.models import ModelFactory
from hotel_cancellation.models.factory import positive_scores
from hotel_cancellation.preprocessing import DataTransformer
from hotel_cancellation.visualization import (
    CLASS_COLORS,
    CLASS_LABELS,
    MODEL_COLORS,
    NEUTRAL,
    PALETTE,
    SEQ_CMAP,
    TEXT,
    TEXT_2,
    savefig,
    set_style,
    suptitle,
)

METRICS = ["accuracy", "precision", "recall", "f1", "roc_auc", "pr_auc"]


def load_final_params() -> dict[str, dict]:
    with open(TABLES / "04_best_params.json") as f:
        params = json.load(f)
    with open(TABLES / "05_mlp_params.json") as f:
        params["mlp"] = json.load(f)
    params["mlp"]["hidden_layers"] = tuple(params["mlp"]["hidden_layers"])
    return params


def build(name: str, params: dict):
    model = (DummyClassifier(strategy="most_frequent") if name == "baseline"
             else ModelFactory.create_model(name, params.get(name, {})))
    return DataTransformer.make_pipeline(model)


def choose_best() -> str:
    """Najlepszy model wg CV ROC AUC (etapy 4 i 5) – zbiór testowy nie bierze udziału w wyborze."""
    cv = pd.concat([pd.read_csv(TABLES / "04_tuning_before_after.csv"),
                    pd.read_csv(TABLES / "05_mlp_before_after.csv")]).query("etap == 'po'")
    ranking = cv.set_index("model")[["cv_roc_auc", "cv_f1", "cv_recall"]].sort_values("cv_roc_auc",
                                                                                     ascending=False)
    section("Ranking modeli wg walidacji krzyżowej (po strojeniu)")
    save_table(ranking, "06_cv_ranking")
    best_display = ranking.index[0]
    return next(k for k, v in ModelFactory.NAMES.items() if v == best_display)


def final_test(params, X_train, X_test, y_train, y_test):
    section("1. Finalne modele – zbiór testowy")
    fitted, scores, rows = {}, {}, []
    for name in ["baseline", *ModelFactory.NAMES]:
        display = "Baseline (Dummy)" if name == "baseline" else ModelFactory.display_name(name)
        pipe = build(name, params)
        t0 = time.perf_counter()
        pipe.fit(X_train, y_train)
        fit_s = time.perf_counter() - t0
        fitted[display], scores[display] = pipe, positive_scores(pipe, X_test)
        rows.append({"model": display, **ClassificationMetrics.summary(y_test, pipe.predict(X_test),
                                                                       scores[display]), "fit_time_s": fit_s})
    final = pd.DataFrame(rows).set_index("model")
    save_table(final, "06_final_test_results")

    models = [m for m in final.index if m != "Baseline (Dummy)"]
    fig, ax = plt.subplots(figsize=(14, 4.8))
    w = 0.8 / len(models)
    x = np.arange(len(METRICS))
    for i, m in enumerate(models):
        ax.bar(x + i * w - 0.4 + w / 2, final.loc[m, METRICS], w * 0.92, color=MODEL_COLORS[m], label=m)
    ax.set_xticks(x, METRICS)
    ax.set(ylim=(0.3, 1.0), title="Finalne modele – zbiór testowy (domyślna reguła decyzyjna)")
    ax.legend(ncols=6, loc="upper center", bbox_to_anchor=(0.5, -0.08))
    ax.grid(axis="x", visible=False)
    savefig(fig, "06_final_comparison")
    return fitted, scores, final, models


def curves(scores, final, models, y_test, best_display) -> None:
    section("2. Krzywe ROC i Precision-Recall")
    fig, axes = plt.subplots(1, 2, figsize=(14, 5.8))
    for m in models:
        fpr, tpr, _ = roc_curve(y_test, scores[m])
        prec, rec, _ = precision_recall_curve(y_test, scores[m])
        lw = 2.8 if m == best_display else 1.5
        axes[0].plot(fpr, tpr, color=MODEL_COLORS[m], lw=lw, label=f"{m} (AUC={final.loc[m, 'roc_auc']:.3f})")
        axes[1].plot(rec, prec, color=MODEL_COLORS[m], lw=lw, label=f"{m} (AUC={final.loc[m, 'pr_auc']:.3f})")
    axes[0].plot([0, 1], [0, 1], ls="--", color=NEUTRAL, lw=1, label="losowy (AUC=0.5)")
    axes[0].set(xlabel="False Positive Rate", ylabel="True Positive Rate (recall)", title="Krzywe ROC")
    axes[1].axhline(y_test.mean(), ls="--", color=NEUTRAL, lw=1, label=f"losowy ({y_test.mean():.3f})")
    axes[1].set(xlabel="Recall", ylabel="Precision", title="Krzywe Precision-Recall")
    axes[0].legend(fontsize=8, loc="lower right")
    axes[1].legend(fontsize=8, loc="lower left")
    for ax in axes:
        ax.set(xlim=(0, 1), ylim=(0, 1.01))
    savefig(fig, "06_roc_pr_curves")


def thresholds(best, best_display, params, X_train, y_train, y_test, test_scores) -> float:
    section(f"3. Wybór progu decyzyjnego – {best_display}")
    # próg wyznaczany na zbiorze walidacyjnym wydzielonym ze zbioru uczącego, a nie na testowym
    X_tr, X_val, y_tr, y_val = train_test_split(X_train, y_train, test_size=VAL_SIZE, stratify=y_train,
                                                random_state=RANDOM_STATE)
    val_scores = positive_scores(build(best, params).fit(X_tr, y_tr), X_val)
    t_dist = ThresholdDetermination.find_min_distance_threshold(y_val, val_scores)
    t_youden = ThresholdDetermination.find_max_youden_threshold(y_val, val_scores)
    probabilistic = val_scores.min() >= 0 and val_scores.max() <= 1
    default = 0.5 if probabilistic else 0.0
    grid = (np.round(np.arange(0.02, 0.99, 0.01), 2) if probabilistic
            else np.linspace(val_scores.min(), val_scores.max(), 97))
    table = ThresholdDetermination.threshold_table(y_val, val_scores, grid)
    save_table(table, "06_threshold_analysis_val", index=False, show=False)
    print(f"Próg min. odległości do (0, 1): {t_dist:.3f}   Próg max Youden J: {t_youden:.3f}")

    fig, axes = plt.subplots(1, 2, figsize=(14, 4.8))
    ax = axes[0]
    for metric, c in [("precision", PALETTE[0]), ("recall", PALETTE[1]), ("f1", PALETTE[2]),
                      ("accuracy", PALETTE[6])]:
        ax.plot(table["threshold"], table[metric], color=c, label=metric)
    for t, lbl in [(default, f"domyślny ({default:g})"), (t_youden, f"Youden ({t_youden:.2f})"),
                   (t_dist, f"min. odległość ({t_dist:.2f})")]:
        ax.axvline(t, color=TEXT_2, ls=":", lw=1)
        ax.text(t + 0.005, 0.03, lbl, rotation=90, fontsize=8, color=TEXT_2, va="bottom")
    ax.set(xlabel="próg decyzyjny", ylabel="wynik", title=f"{best_display} – metryki vs próg (walidacja)")
    ax.legend(loc="center right")
    ax = axes[1]
    fpr, tpr, thr = roc_curve(y_val, val_scores)
    ax.plot(fpr, tpr, color=MODEL_COLORS[best_display], label="krzywa ROC (walidacja)")
    for t, lbl, c in [(t_youden, "Youden", PALETTE[1]), (t_dist, "min. odległość", PALETTE[2])]:
        i = np.argmin(np.abs(thr - t))
        ax.plot(fpr[i], tpr[i], "o", ms=9, color=c, label=f"{lbl}: FPR={fpr[i]:.2f}, TPR={tpr[i]:.2f}")
    ax.plot([0, fpr[np.argmin(np.abs(thr - t_dist))]], [1, tpr[np.argmin(np.abs(thr - t_dist))]],
            ls="--", color=PALETTE[2], lw=1)
    ax.plot(0, 1, "*", ms=12, color=TEXT, label="punkt idealny (0, 1)")
    ax.set(xlabel="False Positive Rate", ylabel="True Positive Rate", title="Progi na krzywej ROC")
    ax.legend(loc="lower right", fontsize=8)
    savefig(fig, "06_threshold_analysis")

    rows = []
    for lbl, t in [("domyślny", default), ("Youden", t_youden), ("min. odległość", t_dist)]:
        pred = (test_scores >= t).astype(int)
        rows.append({"próg": f"{lbl} ({t:.3f})", **ClassificationMetrics.summary(y_test, pred)})
    save_table(pd.DataFrame(rows).set_index("próg"), "06_threshold_test")

    fig, axes = plt.subplots(1, 3, figsize=(15, 4.4))
    for ax, (lbl, t) in zip(axes, [("domyślny", default), ("Youden", t_youden), ("min. odległość", t_dist)]):
        ConfusionMatrixDisplay.from_predictions(y_test, (test_scores >= t).astype(int), ax=ax, cmap=SEQ_CMAP,
                                                colorbar=False, display_labels=["nieanul.", "anul."],
                                                values_format=",")
        ax.set_title(f"próg {lbl} = {t:.2f}")
        ax.grid(False)
    suptitle(fig, f"{best_display} – macierze pomyłek na zbiorze testowym dla różnych progów")
    savefig(fig, "06_confusion_thresholds")

    fig, ax = plt.subplots(figsize=(8, 4))
    for c in (0, 1):
        ax.hist(test_scores[y_test.values == c], bins=50, alpha=0.55, color=CLASS_COLORS[c],
                label=f"prawdziwie {CLASS_LABELS[c]}", histtype="stepfilled")
    ax.axvline(t_youden, color=TEXT, ls="--", lw=1, label=f"próg Youdena ({t_youden:.2f})")
    ax.set(xlabel="przewidywane prawdopodobieństwo anulowania" if probabilistic else "wynik modelu",
           ylabel="liczba rezerwacji", title=f"{best_display} – rozkład przewidywań na zbiorze testowym")
    ax.legend()
    savefig(fig, "06_score_distribution")
    return t_youden


def error_analysis(X_test, y_test, test_scores, threshold, best_display) -> None:
    section("4. Analiza błędów (próg Youdena)")
    err = X_test.assign(y=y_test.values, pred=(test_scores >= threshold).astype(int))
    err["lead_time_bin"] = pd.cut(err["lead_time"], [-1, 7, 30, 90, 180, 365, 1000],
                                  labels=["0–7", "8–30", "31–90", "91–180", "181–365", ">365"])

    def segment(col):
        rows = {}
        for val, d in err.groupby(col, observed=True):
            if len(d) >= 50:
                rows[val] = {"n": len(d), "% anulowanych": d["y"].mean() * 100,
                             **ClassificationMetrics.summary(d["y"], d["pred"])}
        return pd.DataFrame(rows).T

    tables = {c: segment(c) for c in ["hotel", "market_segment", "deposit_type", "customer_type",
                                      "lead_time_bin"]}
    save_table(pd.concat(tables, names=["cecha", "wartość"]), "06_error_analysis", show=False)
    for c in ("market_segment", "lead_time_bin"):
        print(f"{c}:\n{tables[c].round(3).to_string()}\n")

    fig, axes = plt.subplots(1, 2, figsize=(14, 4.4))
    for ax, col in zip(axes, ["lead_time_bin", "market_segment"]):
        t = tables[col]
        x = np.arange(len(t))
        for off, metric, c in [(-0.27, "recall", PALETTE[1]), (0, "precision", PALETTE[0]),
                               (0.27, "accuracy", PALETTE[6])]:
            ax.bar(x + off, t[metric], 0.26, color=c, label=metric)
        ax.set_xticks(x, [f"{i}\n(n={int(n):,})" for i, n in zip(t.index, t["n"])], fontsize=8)
        ax.set(ylim=(0, 1.05), title=f"{best_display} – jakość predykcji wg {col}")
        ax.grid(axis="x", visible=False)
    axes[0].legend(loc="lower left", ncols=3)
    savefig(fig, "06_error_analysis")


def feature_importance(rf_pipe) -> None:
    section("5. Ważność cech – Random Forest (spadek nieczystości Gini)")
    names = rf_pipe.named_steps["prep"].get_feature_names_out()
    imp = pd.Series(rf_pipe.named_steps["model"].feature_importances_, index=names)
    # suma ważności kolumn One-Hot -> ważność oryginalnej cechy
    orig = [n if n in NUM_COLS else next(c for c in CAT_COLS if n.startswith(c + "_")) for n in names]
    agg = imp.groupby(orig).sum().sort_values(ascending=False)
    save_table(agg.rename("ważność").to_frame(), "06_feature_importance", show=False)
    print(agg.head(10).round(4).to_string())
    top = agg.head(15).iloc[::-1]
    fig, ax = plt.subplots(figsize=(8, 6))
    ax.barh(top.index, top.values, color=PALETTE[0], height=0.65)
    ax.set(xlabel="ważność (suma po kolumnach One-Hot)", title="Random Forest – 15 najważniejszych cech")
    ax.grid(axis="y", visible=False)
    savefig(fig, "06_feature_importance")


def temporal_validation(best, params, X_train, X_test, y_test, test_pred, test_scores) -> None:
    section("6. Ograniczenie: walidacja czasowa (uczenie 2015–2016, test 2017)")
    df = load_clean()
    past, future = df[df["arrival_date_year"] <= 2016], df[df["arrival_date_year"] == 2017]
    Xp, yp = split_xy(past)
    Xf, yf = split_xy(future)
    model = build(best, params).fit(Xp, yp)
    rows = [{"walidacja": "losowy podział 80/20", "n_train": len(X_train), "n_test": len(X_test),
             **ClassificationMetrics.summary(y_test, test_pred, test_scores)},
            {"walidacja": "czasowa (2015–16 → 2017)", "n_train": len(Xp), "n_test": len(Xf),
             **ClassificationMetrics.summary(yf, model.predict(Xf), positive_scores(model, Xf))}]
    save_table(pd.DataFrame(rows).set_index("walidacja"), "06_temporal_validation")
    print("% anulowanych wg roku przyjazdu:", df.groupby("arrival_date_year")[TARGET].mean().round(3).to_dict())


def run() -> None:
    set_style()
    X_train, X_test, y_train, y_test = load_dataset()
    params = load_final_params()
    best = choose_best()
    best_display = ModelFactory.display_name(best)
    print(f"Najlepszy model (CV ROC AUC): {best_display}")

    fitted, scores, final, models = final_test(params, X_train, X_test, y_train, y_test)
    curves(scores, final, models, y_test, best_display)
    t = thresholds(best, best_display, params, X_train, y_train, y_test, scores[best_display])
    error_analysis(X_test, y_test, scores[best_display], t, best_display)
    feature_importance(fitted["Random Forest"])
    temporal_validation(best, params, X_train, X_test, y_test, fitted[best_display].predict(X_test),
                        scores[best_display])

    section("7. Zapis najlepszego modelu")
    MODELS.mkdir(parents=True, exist_ok=True)
    joblib.dump(fitted[best_display], MODELS / "best_model.joblib", compress=3)
    with open(MODELS / "best_model_meta.json", "w") as f:
        json.dump({"model": best_display, "params": {k: str(v) for k, v in params.get(best, {}).items()},
                   "threshold_youden": t, "test_metrics": final.loc[best_display].round(4).to_dict()},
                  f, indent=2, ensure_ascii=False)
    print(f"Zapisano models/best_model.joblib ({best_display})")
