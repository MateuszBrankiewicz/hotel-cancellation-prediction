# %% [markdown]
# # 05 · Zaawansowana analiza wyników i podsumowanie
# Finalne modele (po strojeniu) na zbiorze testowym: krzywe ROC i Precision-Recall, wpływ progu
# decyzyjnego, analiza błędów, ważność cech oraz walidacja czasowa (ograniczenia rozwiązania).

# %%
import sys
from pathlib import Path

_here = Path(__file__).resolve().parent if "__file__" in globals() else Path.cwd()
ROOT = next(p for p in [_here, *_here.parents] if (p / "src").is_dir())
sys.path.insert(0, str(ROOT))

import json
import time
import warnings

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.exceptions import ConvergenceWarning
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (ConfusionMatrixDisplay, auc, precision_recall_curve, roc_auc_score,
                             roc_curve)
from sklearn.model_selection import cross_val_predict
from sklearn.neighbors import KNeighborsClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.tree import DecisionTreeClassifier

from src.config import MODELS, RANDOM_STATE, TABLES, TARGET
from src.data import load_clean, load_dataset, split_xy
from src.evaluation import classification_metrics, get_cv, threshold_table
from src.features import make_pipeline
from src.viz import (CLASS_COLORS, CLASS_LABELS, NEUTRAL, PALETTE, SEQ_CMAP, TEXT, TEXT_2,
                     savefig, set_style)

set_style()
warnings.filterwarnings("ignore", category=ConvergenceWarning)
X_train, X_test, y_train, y_test = load_dataset()

with open(TABLES / "04_best_params.json") as f:
    bp = json.load(f)
bp["MLP"]["hidden_layer_sizes"] = tuple(bp["MLP"]["hidden_layer_sizes"])

BUILDERS = {
    "Baseline (Dummy)": lambda: DummyClassifier(strategy="most_frequent"),
    "Regresja logistyczna": lambda: LogisticRegression(max_iter=3000, **bp["Regresja logistyczna"]),
    "KNN": lambda: KNeighborsClassifier(n_neighbors=15),
    "Drzewo decyzyjne": lambda: DecisionTreeClassifier(random_state=RANDOM_STATE),
    "Random Forest": lambda: RandomForestClassifier(random_state=RANDOM_STATE, n_jobs=-1, **bp["Random Forest"]),
    "Gradient Boosting": lambda: HistGradientBoostingClassifier(random_state=RANDOM_STATE, **bp["Gradient Boosting"]),
    "MLP": lambda: MLPClassifier(**bp["MLP"]),
}

# Wybór najlepszego modelu na podstawie walidacji krzyżowej (NIE zbioru testowego)
cv03 = pd.read_csv(TABLES / "03_cv_default.csv", index_col="model")
cv04 = pd.read_csv(TABLES / "04_tuning_before_after.csv").query("etap == 'po'").set_index("model")
cv_all = pd.concat([cv03.loc[["Baseline (Dummy)", "KNN", "Drzewo decyzyjne"], ["roc_auc", "f1"]],
                    cv04[["cv_roc_auc", "cv_f1"]].rename(columns=lambda c: c.removeprefix("cv_"))])
BEST = cv_all["roc_auc"].idxmax()
print("Ranking wg CV ROC AUC:\n", cv_all.sort_values("roc_auc", ascending=False).round(4))
print(f"\nNajlepszy model (CV): {BEST}")

# %% [markdown]
# ## 1. Finalne modele na zbiorze testowym

# %%
fitted, proba, rows = {}, {}, []
for name, build in BUILDERS.items():
    pipe = make_pipeline(build())
    t0 = time.perf_counter()
    pipe.fit(X_train, y_train)
    fit_s = time.perf_counter() - t0
    fitted[name] = pipe
    proba[name] = pipe.predict_proba(X_test)[:, 1]
    rows.append({"model": name, **classification_metrics(y_test, (proba[name] >= 0.5).astype(int),
                                                         proba[name]),
                 "cv_roc_auc": cv_all.loc[name, "roc_auc"], "fit_time_s": fit_s})
final = pd.DataFrame(rows).set_index("model")
final.round(4).to_csv(TABLES / "05_final_test_results.csv")
print(final.round(4))

# %%
metrics = ["accuracy", "precision", "recall", "f1", "roc_auc", "pr_auc"]
models = [m for m in final.index if m != "Baseline (Dummy)"]
fig, ax = plt.subplots(figsize=(14, 4.8))
w = 0.8 / len(models)
x = np.arange(len(metrics))
for i, m in enumerate(models):
    ax.bar(x + i * w - 0.4 + w / 2, final.loc[m, metrics], w * 0.92, color=PALETTE[i], label=m)
ax.set_xticks(x, metrics)
ax.set_ylim(0.4, 1.0)
ax.set_title("Finalne modele – zbiór testowy (próg 0.5)")
ax.legend(ncols=6, loc="upper center", bbox_to_anchor=(0.5, -0.08))
ax.grid(axis="x", visible=False)
savefig(fig, "05_final_comparison")

# %% [markdown]
# ## 2. Krzywe ROC i Precision-Recall

# %%
fig, axes = plt.subplots(1, 2, figsize=(14, 5.8))
for i, m in enumerate(models):
    fpr, tpr, _ = roc_curve(y_test, proba[m])
    prec, rec, _ = precision_recall_curve(y_test, proba[m])
    lw = 2.6 if m == BEST else 1.5
    axes[0].plot(fpr, tpr, color=PALETTE[i], lw=lw, label=f"{m} (AUC={final.loc[m, 'roc_auc']:.3f})")
    axes[1].plot(rec, prec, color=PALETTE[i], lw=lw, label=f"{m} (AP={final.loc[m, 'pr_auc']:.3f})")
axes[0].plot([0, 1], [0, 1], ls="--", color=NEUTRAL, lw=1, label="losowy (AUC=0.5)")
axes[0].set(xlabel="False Positive Rate", ylabel="True Positive Rate (recall)", title="Krzywe ROC")
axes[1].axhline(y_test.mean(), ls="--", color=NEUTRAL, lw=1, label=f"losowy (AP={y_test.mean():.3f})")
axes[1].set(xlabel="Recall", ylabel="Precision", title="Krzywe Precision-Recall")
for ax in axes:
    ax.legend(fontsize=8, loc="lower right" if ax is axes[0] else "lower left")
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1.01)
savefig(fig, "05_roc_pr_curves")

# %% [markdown]
# ## 3. Wpływ progu decyzyjnego (najlepszy model)
# Próg wybieramy na predykcjach out-of-fold ze zbioru **treningowego** (5-fold `cross_val_predict`),
# a dopiero potem sprawdzamy go na zbiorze testowym – inaczej próg byłby „dopasowany do testu”.
#
# Kryteria: (a) maksymalne F1, (b) minimalny koszt przy założeniu, że **niewykryte anulowanie (FN)
# kosztuje hotel 2× więcej niż fałszywy alarm (FP)** – pusty pokój vs. niepotrzebny kontakt / overbooking.

# %%
COST_FN, COST_FP = 2.0, 1.0
oof = cross_val_predict(make_pipeline(BUILDERS[BEST]()), X_train, y_train, cv=get_cv(),
                        method="predict_proba", n_jobs=-1)[:, 1]
thr = threshold_table(y_train, oof)
yt = y_train.values
thr["cost"] = [(COST_FN * ((oof < t) & (yt == 1)).sum() + COST_FP * ((oof >= t) & (yt == 0)).sum()) / len(yt)
               for t in thr["threshold"]]
t_f1 = float(thr.loc[thr["f1"].idxmax(), "threshold"])
t_cost = float(thr.loc[thr["cost"].idxmin(), "threshold"])
thr.round(4).to_csv(TABLES / "05_threshold_analysis_train_oof.csv", index=False)
print(f"Próg max F1 = {t_f1:.2f}   Próg min kosztu (FN={COST_FN:g}, FP={COST_FP:g}) = {t_cost:.2f}")

fig, axes = plt.subplots(1, 2, figsize=(14, 4.6))
ax = axes[0]
for metric, c in [("precision", PALETTE[0]), ("recall", PALETTE[1]), ("f1", PALETTE[2]), ("accuracy", PALETTE[6])]:
    ax.plot(thr["threshold"], thr[metric], color=c, label=metric)
for t, lbl in [(0.5, "0.5"), (t_f1, f"max F1 ({t_f1:.2f})"), (t_cost, f"min koszt ({t_cost:.2f})")]:
    ax.axvline(t, color=TEXT_2, ls=":", lw=1)
    ax.text(t + 0.005, 0.03, lbl, rotation=90, fontsize=8, color=TEXT_2, va="bottom")
ax.set(xlabel="próg decyzyjny", ylabel="wynik", title=f"{BEST} – metryki vs próg (OOF, zbiór uczący)")
ax.legend(loc="center right")
ax = axes[1]
ax.plot(thr["threshold"], thr["cost"], color=PALETTE[7])
ax.plot(t_cost, thr["cost"].min(), "o", color=PALETTE[7], ms=8)
ax.set(xlabel="próg decyzyjny", ylabel="średni koszt na rezerwację",
       title=f"Koszt błędów (FN = {COST_FN:g}×, FP = {COST_FP:g}×)")
savefig(fig, "05_threshold_analysis")

# %%
p_best = proba[BEST]
thr_test = pd.DataFrame([{"próg": f"{lbl} ({t:.2f})", **classification_metrics(y_test, (p_best >= t).astype(int), p_best),
                          "koszt": (COST_FN * ((p_best < t) & (y_test.values == 1)).sum()
                                    + COST_FP * ((p_best >= t) & (y_test.values == 0)).sum()) / len(y_test)}
                         for lbl, t in [("domyślny", 0.5), ("max F1", t_f1), ("min koszt", t_cost)]])
thr_test = thr_test.drop(columns=["roc_auc", "pr_auc"]).set_index("próg")
thr_test.round(4).to_csv(TABLES / "05_threshold_test.csv")
print(thr_test.round(4))

fig, axes = plt.subplots(1, 3, figsize=(15, 4.4))
for ax, (lbl, t) in zip(axes, [("0.5", 0.5), (f"max F1 = {t_f1:.2f}", t_f1), (f"min koszt = {t_cost:.2f}", t_cost)]):
    ConfusionMatrixDisplay.from_predictions(y_test, (p_best >= t).astype(int), ax=ax, cmap=SEQ_CMAP,
                                            colorbar=False, display_labels=["nieanul.", "anul."],
                                            values_format=",")
    ax.set_title(f"próg {lbl}")
    ax.grid(False)
fig.suptitle(f"{BEST} – macierze pomyłek na zbiorze testowym dla różnych progów",
             x=0.01, ha="left", fontsize=13, fontweight="bold")
savefig(fig, "05_confusion_thresholds")

fig, ax = plt.subplots(figsize=(8, 4))
for c in (0, 1):
    ax.hist(p_best[y_test.values == c], bins=50, alpha=0.55, color=CLASS_COLORS[c],
            label=f"prawdziwie {CLASS_LABELS[c]}", histtype="stepfilled")
ax.axvline(t_f1, color=TEXT, ls="--", lw=1, label=f"próg max F1 ({t_f1:.2f})")
ax.set(xlabel="przewidywane prawdopodobieństwo anulowania", ylabel="liczba rezerwacji",
       title=f"{BEST} – rozkład przewidywanych prawdopodobieństw")
ax.legend()
savefig(fig, "05_probability_distribution")

# %% [markdown]
# ## 4. Analiza błędów – gdzie model się myli?

# %%
pred = (p_best >= t_f1).astype(int)
err = X_test.assign(y=y_test.values, pred=pred, proba=p_best)
err["lead_time_bin"] = pd.cut(err["lead_time"], [-1, 7, 30, 90, 180, 365, 1000],
                              labels=["0–7", "8–30", "31–90", "91–180", "181–365", ">365"])


def segment_errors(col):
    g = err.groupby(col, observed=True)
    out = pd.DataFrame({
        "n": g.size(),
        "% anulowanych": g["y"].mean() * 100,
        "recall": g.apply(lambda d: ((d.pred == 1) & (d.y == 1)).sum() / max((d.y == 1).sum(), 1)),
        "precision": g.apply(lambda d: ((d.pred == 1) & (d.y == 1)).sum() / max((d.pred == 1).sum(), 1)),
        "accuracy": g.apply(lambda d: (d.pred == d.y).mean()),
    })
    return out[out["n"] >= 50]


seg_tables = {c: segment_errors(c) for c in ["hotel", "market_segment", "deposit_type", "customer_type", "lead_time_bin"]}
pd.concat(seg_tables, names=["cecha", "wartość"]).round(3).to_csv(TABLES / "05_error_analysis.csv")
for c, t in seg_tables.items():
    print(f"\n{c}:\n", t.round(3))

fig, axes = plt.subplots(1, 2, figsize=(14, 4.4))
for ax, col in zip(axes, ["lead_time_bin", "market_segment"]):
    t = seg_tables[col]
    x = np.arange(len(t))
    ax.bar(x - 0.27, t["recall"], 0.26, color=PALETTE[1], label="recall")
    ax.bar(x, t["precision"], 0.26, color=PALETTE[0], label="precision")
    ax.bar(x + 0.27, t["accuracy"], 0.26, color=PALETTE[6], label="accuracy")
    ax.set_xticks(x, [f"{i}\n(n={n:,})" for i, n in zip(t.index, t["n"])], fontsize=8)
    ax.set_ylim(0, 1.05)
    ax.set_title(f"Jakość predykcji wg {col}")
    ax.grid(axis="x", visible=False)
axes[0].legend(loc="lower left", ncols=3)
savefig(fig, "05_error_analysis")

# %% [markdown]
# ## 5. Ważność cech (permutation importance, zbiór testowy)

# %%
sample = X_test.sample(5000, random_state=RANDOM_STATE)
pi = permutation_importance(fitted[BEST], sample, y_test.loc[sample.index], scoring="roc_auc",
                            n_repeats=5, random_state=RANDOM_STATE, n_jobs=-1)
imp = pd.DataFrame({"cecha": sample.columns, "spadek_roc_auc": pi.importances_mean,
                    "std": pi.importances_std}).sort_values("spadek_roc_auc", ascending=False)
imp.round(5).to_csv(TABLES / "05_permutation_importance.csv", index=False)
top = imp.head(15).iloc[::-1]
fig, ax = plt.subplots(figsize=(8, 6))
ax.barh(top["cecha"], top["spadek_roc_auc"], xerr=top["std"], color=PALETTE[0], height=0.65,
        error_kw={"elinewidth": 0.8, "ecolor": TEXT})
ax.set(xlabel="spadek ROC AUC po permutacji cechy", title=f"{BEST} – 15 najważniejszych cech")
ax.grid(axis="y", visible=False)
savefig(fig, "05_permutation_importance")
print(imp.head(15).round(4).to_string(index=False))

# %% [markdown]
# ## 6. Ograniczenie: walidacja czasowa
# Podział losowy zakłada, że przyszłość wygląda jak przeszłość. Sprawdzamy realistyczny scenariusz:
# uczenie na przyjazdach z lat 2015–2016, test na przyjazdach z 2017 r.

# %%
df = load_clean()
past, future = df[df["arrival_date_year"] <= 2016], df[df["arrival_date_year"] == 2017]
Xp, yp = split_xy(past)
Xf, yf = split_xy(future)
temporal = make_pipeline(BUILDERS[BEST]()).fit(Xp, yp)
pf = temporal.predict_proba(Xf)[:, 1]
temp_df = pd.DataFrame([
    {"walidacja": "losowy podział 80/20", "n_train": len(X_train), "n_test": len(X_test),
     **classification_metrics(y_test, (p_best >= 0.5).astype(int), p_best)},
    {"walidacja": "czasowa (2015–16 → 2017)", "n_train": len(Xp), "n_test": len(Xf),
     **classification_metrics(yf, (pf >= 0.5).astype(int), pf)},
]).set_index("walidacja")
temp_df.round(4).to_csv(TABLES / "05_temporal_validation.csv")
print(temp_df.round(4))
print("\n% anulowanych wg roku:", df.groupby("arrival_date_year")[TARGET].mean().round(3).to_dict())

# %% [markdown]
# ## 7. Zapis najlepszego modelu

# %%
joblib.dump(fitted[BEST], MODELS / "best_model.joblib", compress=3)
with open(MODELS / "best_model_meta.json", "w") as f:
    json.dump({"model": BEST, "params": {k: str(v) for k, v in bp.get(BEST, {}).items()},
               "threshold_max_f1": t_f1, "threshold_min_cost": t_cost,
               "test_metrics_at_0.5": final.loc[BEST].round(4).to_dict()}, f, indent=2, ensure_ascii=False)
print(f"Zapisano: models/best_model.joblib ({BEST})")
