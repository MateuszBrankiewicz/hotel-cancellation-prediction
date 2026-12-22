# %% [markdown]
# # 04 · Strojenie hiperparametrów i sieć neuronowa (MLP)
# * GridSearchCV (regresja logistyczna) i RandomizedSearchCV (Random Forest, Gradient Boosting),
#   kryterium wyboru: ROC AUC (niezależne od progu), porównanie przed / po.
# * Sieć MLP: dobór architektury i wpływ parametrów (aktywacja, regularyzacja, learning rate, early stopping),
#   porównanie z modelami klasycznymi.

# %%
import sys
from pathlib import Path

_here = Path(__file__).resolve().parent if "__file__" in globals() else Path.cwd()
ROOT = next(p for p in [_here, *_here.parents] if (p / "src").is_dir())
sys.path.insert(0, str(ROOT))

import json
import time
import warnings

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from scipy.stats import loguniform, randint
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GridSearchCV, RandomizedSearchCV, train_test_split
from sklearn.neural_network import MLPClassifier
from threadpoolctl import threadpool_limits

from src.config import RANDOM_STATE, TABLES
from src.data import load_dataset
from src.evaluation import SCORING, classification_metrics, cv_evaluate, evaluate_on_test, get_cv
from src.features import build_preprocessor, make_pipeline
from src.viz import NEUTRAL, PALETTE, TEXT, TEXT_2, savefig, set_style

set_style()
warnings.filterwarnings("ignore", category=ConvergenceWarning)
X_train, X_test, y_train, y_test = load_dataset()
cv_default = pd.read_csv(TABLES / "03_cv_default.csv", index_col="model")
test_default = pd.read_csv(TABLES / "03_test_default.csv", index_col="model")

# %% [markdown]
# ## 1. Strojenie modeli klasycznych

# %%
searches = {
    "Regresja logistyczna": GridSearchCV(
        make_pipeline(LogisticRegression(max_iter=3000)),
        param_grid={
            "model__C": [0.01, 0.1, 1, 10, 100],
            "model__class_weight": [None, "balanced"],
        },
        cv=get_cv(5), scoring=SCORING, refit="roc_auc", n_jobs=-1),
    "Random Forest": RandomizedSearchCV(
        make_pipeline(RandomForestClassifier(random_state=RANDOM_STATE)),
        param_distributions={
            "model__n_estimators": [200, 300, 500],
            "model__max_depth": [None, 15, 25, 35],
            "model__min_samples_leaf": [1, 2, 4],
            "model__max_features": ["sqrt", "log2", 0.2],
            "model__class_weight": [None, "balanced", "balanced_subsample"],
        },
        n_iter=20, cv=get_cv(3), scoring=SCORING, refit="roc_auc", n_jobs=-1,
        random_state=RANDOM_STATE),
    "Gradient Boosting": RandomizedSearchCV(
        make_pipeline(HistGradientBoostingClassifier(random_state=RANDOM_STATE)),
        param_distributions={
            "model__learning_rate": loguniform(0.02, 0.3),
            "model__max_iter": [200, 400, 800],
            "model__max_leaf_nodes": [15, 31, 63, 127],
            "model__min_samples_leaf": [10, 20, 50, 100],
            "model__l2_regularization": [0.0, 0.1, 1.0, 10.0],
            "model__class_weight": [None, "balanced"],
        },
        n_iter=30, cv=get_cv(3), scoring=SCORING, refit="roc_auc", n_jobs=-1,
        random_state=RANDOM_STATE),
}

best_params, tuned, rows = {}, {}, []
for name, search in searches.items():
    t0 = time.perf_counter()
    search.fit(X_train, y_train)
    elapsed = time.perf_counter() - t0
    params = {k.removeprefix("model__"): v for k, v in search.best_params_.items()}
    best_params[name] = params
    tuned[name] = search.best_estimator_
    pd.DataFrame(search.cv_results_).sort_values("rank_test_roc_auc").head(15).to_csv(
        TABLES / f"04_search_{name.replace(' ', '_').lower()}.csv", index=False)
    # dla uczciwego porównania: ten sam 5-fold CV co modele domyślne
    cv_tuned = cv_evaluate(make_pipeline(type(search.estimator.named_steps["model"])(
        **{**search.estimator.named_steps["model"].get_params(), **params})), X_train, y_train)
    test_tuned = evaluate_on_test(search.best_estimator_, X_test, y_test)
    for stage, cvr, tst in [("przed", cv_default.loc[name], test_default.loc[name]),
                            ("po", cv_tuned, test_tuned)]:
        rows.append({"model": name, "etap": stage,
                     **{f"cv_{k}": cvr[k] for k in SCORING},
                     **{f"test_{k}": tst[k] for k in ["accuracy", "precision", "recall", "f1", "roc_auc"]}})
    print(f"{name}: {elapsed:.0f}s, najlepsze parametry: {params}")
    print(f"   CV ROC AUC {cv_default.loc[name, 'roc_auc']:.4f} -> {cv_tuned['roc_auc']:.4f}"
          f"   CV F1 {cv_default.loc[name, 'f1']:.4f} -> {cv_tuned['f1']:.4f}")

tuning_df = pd.DataFrame(rows)
tuning_df.round(4).to_csv(TABLES / "04_tuning_before_after.csv", index=False)

# %% [markdown]
# ## 2. Przed vs po optymalizacji

# %%
fig, axes = plt.subplots(1, 3, figsize=(15, 4.2), sharey=False)
for ax, metric in zip(axes, ["cv_roc_auc", "cv_f1", "cv_recall"]):
    pv = tuning_df.pivot(index="model", columns="etap", values=metric)[["przed", "po"]]
    x = np.arange(len(pv))
    ax.bar(x - 0.2, pv["przed"], 0.38, color=NEUTRAL, label="przed (domyślne)")
    ax.bar(x + 0.2, pv["po"], 0.38, color=PALETTE[0], label="po strojeniu")
    for i, (a, b) in enumerate(zip(pv["przed"], pv["po"])):
        ax.text(i + 0.2, b + 0.005, f"{b:.3f}\n({b - a:+.3f})", ha="center", fontsize=8, color=TEXT)
    ax.set_xticks(x, pv.index, fontsize=9)
    lo = pv.values.min()
    ax.set_ylim(max(0, lo - 0.1), min(1.0, pv.values.max() + 0.06))
    ax.set_title(metric.replace("cv_", "CV ").upper())
    ax.grid(axis="x", visible=False)
axes[0].legend(loc="lower left")
fig.suptitle("Strojenie hiperparametrów – walidacja krzyżowa (5-fold) przed i po",
             x=0.01, ha="left", fontsize=13, fontweight="bold")
savefig(fig, "04_tuning_before_after")

# %% [markdown]
# ## 3. Sieć neuronowa MLP
# **Architektura:** wejście = 158 cech po One-Hot Encoding i standaryzacji (standaryzacja jest kluczowa
# dla zbieżności spadku gradientu), warstwy ukryte z ReLU, wyjście – 1 neuron z funkcją logistyczną
# (klasyfikacja binarna, funkcja straty: entropia krzyżowa), optymalizator Adam, early stopping.
#
# Badanie parametrów: zbiór treningowy dzielony na część uczącą (80%) i walidacyjną (20%);
# parametry dobierane krok po kroku (zachłannie) wg ROC AUC na walidacji.

# %%
X_tr, X_val, y_tr, y_val = train_test_split(X_train, y_train, test_size=0.2, stratify=y_train,
                                            random_state=RANDOM_STATE)
prep = build_preprocessor("standard").fit(X_tr)
A_tr, A_val = prep.transform(X_tr), prep.transform(X_val)
print("Wejście sieci:", A_tr.shape[1], "cech")

MLP_BASE = dict(hidden_layer_sizes=(64,), activation="relu", alpha=1e-4, learning_rate_init=1e-3,
                batch_size=256, early_stopping=True, validation_fraction=0.1, n_iter_no_change=10,
                max_iter=300, random_state=RANDOM_STATE)


def fit_mlp(params):
    with threadpool_limits(1):
        t0 = time.perf_counter()
        clf = MLPClassifier(**params).fit(A_tr, y_tr)
        elapsed = time.perf_counter() - t0
        proba = clf.predict_proba(A_val)[:, 1]
        train_proba = clf.predict_proba(A_tr)[:, 1]
    m = classification_metrics(y_val, (proba >= 0.5).astype(int), proba)
    return {**m, "train_roc_auc": classification_metrics(y_tr, (train_proba >= 0.5).astype(int),
                                                         train_proba)["roc_auc"],
            "epochs": clf.n_iter_, "time_s": elapsed, "loss_curve": clf.loss_curve_}


def sweep(param, values, base):
    configs = [{**base, param: v} for v in values]
    results = Parallel(n_jobs=min(len(configs), 8))(delayed(fit_mlp)(c) for c in configs)
    df = pd.DataFrame([{"parametr": param, "wartość": str(v), **r} for v, r in zip(values, results)])
    best = values[int(df["roc_auc"].idxmax())]
    print(df.drop(columns="loss_curve").round(4).to_string(index=False))
    print(f"→ najlepsze {param} = {best}\n")
    return df, best


sweeps = {}
params = dict(MLP_BASE)
plan = [
    ("hidden_layer_sizes", [(16,), (64,), (128,), (256,), (64, 32), (128, 64), (256, 128), (256, 128, 64)]),
    ("activation", ["relu", "tanh", "logistic"]),
    ("alpha", [1e-5, 1e-4, 1e-3, 1e-2, 1e-1, 1.0]),
    ("learning_rate_init", [1e-4, 3e-4, 1e-3, 3e-3, 1e-2]),
    ("batch_size", [64, 256, 1024]),
]
for param, values in plan:
    sweeps[param], params[param] = sweep(param, values, params)

# early stopping: wpływ na przeuczenie (ta sama sieć, 150 epok bez zatrzymania)
sweeps["early_stopping"], _ = sweep("early_stopping", [True, False], {**params, "max_iter": 150})
mlp_params = params
sweep_df = pd.concat(sweeps.values(), ignore_index=True)
sweep_df.drop(columns="loss_curve").round(4).to_csv(TABLES / "04_mlp_sweeps.csv", index=False)
print("Finalne parametry MLP:", mlp_params)

# %%
fig, axes = plt.subplots(2, 3, figsize=(15, 8))
for ax, (param, df) in zip(axes.flat, sweeps.items()):
    x = np.arange(len(df))
    ax.plot(x, df["train_roc_auc"], "o--", color=NEUTRAL, ms=6, label="ROC AUC (uczący)")
    ax.plot(x, df["roc_auc"], "o-", color=PALETTE[0], ms=7, label="ROC AUC (walidacja)")
    ax.plot(x, df["f1"], "s-", color=PALETTE[1], ms=7, label="F1 (walidacja)")
    best = df["roc_auc"].idxmax()
    ax.plot(best, df.loc[best, "roc_auc"], "o", ms=13, mfc="none", mec=TEXT, mew=1.5)
    ax.set_xticks(x, df["wartość"], rotation=30 if param == "hidden_layer_sizes" else 0, fontsize=8)
    ax.set_title(param)
    ax.grid(axis="x", visible=False)
axes.flat[0].legend(fontsize=8, loc="lower right")
fig.suptitle("MLP – wpływ parametrów (zbiór walidacyjny; kółko = wybrana wartość)",
             x=0.01, ha="left", fontsize=13, fontweight="bold")
savefig(fig, "04_mlp_parameter_sweeps")

fig, axes = plt.subplots(1, 2, figsize=(14, 4.2))
arch = sweeps["hidden_layer_sizes"]
for i, (_, r) in enumerate(arch.iterrows()):
    axes[0].plot(r["loss_curve"], color=PALETTE[i % len(PALETTE)], lw=1.5, label=r["wartość"])
axes[0].set_xlabel("epoka")
axes[0].set_ylabel("strata (log-loss, zbiór uczący)")
axes[0].set_title("Krzywe uczenia – różne architektury")
axes[0].legend(ncols=2, fontsize=8)
es = sweeps["early_stopping"]
for i, (_, r) in enumerate(es.iterrows()):
    lbl = f"early stopping={r['wartość']}  (val ROC AUC {r['roc_auc']:.3f})"
    axes[1].plot(r["loss_curve"], color=PALETTE[i], label=lbl)
axes[1].set_xlabel("epoka")
axes[1].set_title("Early stopping vs uczenie do 150 epok")
axes[1].legend(fontsize=8)
savefig(fig, "04_mlp_learning_curves")

# %% [markdown]
# ## 4. MLP przed / po i porównanie z modelami klasycznymi

# %%
mlp_default = make_pipeline(MLPClassifier(random_state=RANDOM_STATE))  # (100,), max_iter=200, bez ES
mlp_final = make_pipeline(MLPClassifier(**mlp_params))
mlp_rows = []
for stage, pipe in [("przed", mlp_default), ("po", mlp_final)]:
    cvr = cv_evaluate(pipe, X_train, y_train)
    pipe.fit(X_train, y_train)
    tst = evaluate_on_test(pipe, X_test, y_test)
    mlp_rows.append({"model": "MLP", "etap": stage, **{f"cv_{k}": cvr[k] for k in SCORING},
                     **{f"test_{k}": tst[k] for k in ["accuracy", "precision", "recall", "f1", "roc_auc"]},
                     "cv_fit_time_s": cvr["fit_time_s"]})
    print(f"MLP {stage}: CV ROC AUC={cvr['roc_auc']:.4f} F1={cvr['f1']:.4f}")
tuning_df = pd.concat([tuning_df, pd.DataFrame(mlp_rows)], ignore_index=True)
tuning_df.round(4).to_csv(TABLES / "04_tuning_before_after.csv", index=False)

best_params["MLP"] = {k: (list(v) if isinstance(v, tuple) else v) for k, v in mlp_params.items()}
with open(TABLES / "04_best_params.json", "w") as f:
    json.dump(best_params, f, indent=2, default=lambda o: o.item() if hasattr(o, "item") else str(o))

after = tuning_df[tuning_df["etap"] == "po"].set_index("model")
print("\nPo strojeniu (CV 5-fold):\n", after[[f"cv_{k}" for k in SCORING]].round(4))
