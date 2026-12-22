# %% [markdown]
# # 03 · Porównanie modeli + walidacja krzyżowa
# Baseline + 5 klasycznych modeli, 5-krotna stratyfikowana walidacja krzyżowa na zbiorze treningowym,
# ocena na zbiorze testowym oraz wpływ sposobu przetwarzania danych (skalowanie, selekcja cech, PCA).

# %%
import sys
from pathlib import Path

_here = Path(__file__).resolve().parent if "__file__" in globals() else Path.cwd()
ROOT = next(p for p in [_here, *_here.parents] if (p / "src").is_dir())
sys.path.insert(0, str(ROOT))

import time

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import ConfusionMatrixDisplay
from sklearn.neighbors import KNeighborsClassifier
from sklearn.tree import DecisionTreeClassifier

from src.config import RANDOM_STATE, TABLES
from src.data import load_dataset
from src.evaluation import cv_evaluate, evaluate_on_test
from src.features import make_pipeline
from src.viz import PALETTE, SEQ_CMAP, TEXT, savefig, set_style

set_style()
X_train, X_test, y_train, y_test = load_dataset()


def default_models():
    return {
        "Baseline (Dummy)": DummyClassifier(strategy="most_frequent"),
        "Regresja logistyczna": LogisticRegression(max_iter=3000),
        "KNN": KNeighborsClassifier(n_neighbors=15),
        "Drzewo decyzyjne": DecisionTreeClassifier(random_state=RANDOM_STATE),
        "Random Forest": RandomForestClassifier(n_estimators=200, random_state=RANDOM_STATE),
        "Gradient Boosting": HistGradientBoostingClassifier(random_state=RANDOM_STATE),
    }


# %% [markdown]
# ## 1–2. Modele z parametrami domyślnymi – walidacja krzyżowa (5-fold) i test

# %%
cv_rows, test_rows, fitted = [], [], {}
for name, model in default_models().items():
    pipe = make_pipeline(model)
    cv = cv_evaluate(pipe, X_train, y_train)
    t0 = time.perf_counter()
    pipe.fit(X_train, y_train)
    fit_s = time.perf_counter() - t0
    fitted[name] = pipe
    cv_rows.append({"model": name, **cv})
    test_rows.append({"model": name, **evaluate_on_test(pipe, X_test, y_test), "fit_time_s": fit_s})
    print(f"{name:22s} CV F1={cv['f1']:.4f}±{cv['f1_std']:.4f}  CV ROC AUC={cv['roc_auc']:.4f}")

cv_df = pd.DataFrame(cv_rows).set_index("model")
test_df = pd.DataFrame(test_rows).set_index("model")
cv_df.round(4).to_csv(TABLES / "03_cv_default.csv")
test_df.round(4).to_csv(TABLES / "03_test_default.csv")
print("\nWalidacja krzyżowa (średnia):\n", cv_df[["accuracy", "precision", "recall", "f1", "roc_auc"]].round(4))
print("\nZbiór testowy:\n", test_df.round(4))

# %% [markdown]
# ## 3. Wykresy porównawcze

# %%
metrics = ["accuracy", "precision", "recall", "f1", "roc_auc"]
models = [m for m in cv_df.index if m != "Baseline (Dummy)"]
fig, ax = plt.subplots(figsize=(13, 4.8))
w = 0.8 / len(models)
x = np.arange(len(metrics))
for i, m in enumerate(models):
    ax.bar(x + i * w - 0.4 + w / 2, cv_df.loc[m, metrics], w * 0.92,
           yerr=cv_df.loc[m, [f"{k}_std" for k in metrics]], capsize=2,
           color=PALETTE[i], label=m, error_kw={"elinewidth": 0.8, "ecolor": TEXT})
ax.set_xticks(x, metrics)
ax.set_ylim(0.4, 1.0)
ax.set_ylabel("wynik (średnia z 5 foldów ± odch. std.)")
ax.set_title("Porównanie modeli – walidacja krzyżowa (parametry domyślne)")
ax.legend(ncols=5, loc="upper center", bbox_to_anchor=(0.5, -0.08))
ax.grid(axis="x", visible=False)
savefig(fig, "03_cv_comparison")

fig, axes = plt.subplots(2, 3, figsize=(13, 8))
for ax, (name, pipe) in zip(axes.flat, fitted.items()):
    ConfusionMatrixDisplay.from_estimator(pipe, X_test, y_test, ax=ax, cmap=SEQ_CMAP, colorbar=False,
                                          display_labels=["nieanul.", "anul."], values_format=",")
    ax.set_title(name)
    ax.grid(False)
fig.suptitle("Macierze pomyłek – zbiór testowy (próg 0.5)", x=0.01, ha="left", fontsize=13,
             fontweight="bold")
savefig(fig, "03_confusion_matrices")

# %% [markdown]
# ## 4. Wpływ przetwarzania danych na jakość modeli
# Trzy modele o różnej wrażliwości na skalę cech: regresja logistyczna (liniowy), KNN (odległościowy),
# Random Forest (drzewiasty). Warianty: bez skalowania / StandardScaler / MinMaxScaler / RobustScaler /
# selekcja 30 najlepszych cech (ANOVA F) / PCA (95% wariancji).

# %%
variants = {
    "bez skalowania": ("none", None),
    "StandardScaler": ("standard", None),
    "MinMaxScaler": ("minmax", None),
    "RobustScaler": ("robust", None),
    "SelectKBest (k=30)": ("standard", ("kbest", 30)),
    "PCA (95% war.)": ("standard", ("pca", 0.95)),
}
prep_models = {
    "Regresja logistyczna": lambda: LogisticRegression(max_iter=3000),
    "KNN": lambda: KNeighborsClassifier(n_neighbors=15),
    "Random Forest": lambda: RandomForestClassifier(n_estimators=200, random_state=RANDOM_STATE),
}
rows = []
for mname, mk in prep_models.items():
    for vname, (scaler, reducer) in variants.items():
        res = cv_evaluate(make_pipeline(mk(), scaler, reducer), X_train, y_train,
                          scoring=["f1", "roc_auc"])
        rows.append({"model": mname, "wariant": vname, "f1": res["f1"], "roc_auc": res["roc_auc"],
                     "fit_time_s": res["fit_time_s"]})
        print(f"{mname:22s} {vname:20s} F1={res['f1']:.4f} ROC AUC={res['roc_auc']:.4f}")
prep_df = pd.DataFrame(rows)
prep_df.round(4).to_csv(TABLES / "03_preprocessing_comparison.csv", index=False)

fig, axes = plt.subplots(1, 2, figsize=(14, 3.8))
for ax, metric in zip(axes, ["f1", "roc_auc"]):
    pivot = prep_df.pivot(index="model", columns="wariant", values=metric)[list(variants)]
    sns.heatmap(pivot, annot=True, fmt=".3f", cmap=SEQ_CMAP, cbar=False, linewidths=2,
                linecolor="white", ax=ax, annot_kws={"size": 9})
    ax.set_title(f"CV {metric.upper()} – wpływ przetwarzania danych")
    ax.set_xlabel("")
    ax.set_ylabel("")
    ax.tick_params(axis="x", rotation=30)
    ax.grid(False)
savefig(fig, "03_preprocessing_heatmap")

# %% [markdown]
# ## Wnioski
# Patrz README – zespoły drzew (Random Forest, Gradient Boosting) wyraźnie wygrywają z modelami
# liniowymi i KNN; KNN bez skalowania traci najwięcej; PCA i selekcja cech skracają uczenie,
# ale kosztem jakości.
