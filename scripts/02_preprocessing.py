# %% [markdown]
# # 02 · Przygotowanie danych
# Czyszczenie, inżynieria cech, podział train/test, pipeline przetwarzania, selekcja cech, PCA
# oraz eksperyment: wpływ duplikatów na ocenę modelu.

# %%
import sys
from pathlib import Path

_here = Path(__file__).resolve().parent if "__file__" in globals() else Path.cwd()
ROOT = next(p for p in [_here, *_here.parents] if (p / "src").is_dir())
sys.path.insert(0, str(ROOT))

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.feature_selection import f_classif, mutual_info_classif

from src.config import RANDOM_STATE, TABLES, TARGET
from src.data import clean, load_dataset, load_raw, add_features, split_xy
from src.evaluation import cv_evaluate
from src.features import build_preprocessor, make_pipeline
from src.viz import CLASS_COLORS, CLASS_LABELS, PALETTE, TEXT, TEXT_2, savefig, set_style

set_style()

# %% [markdown]
# ## 1. Czyszczenie danych
# Kolejność: duplikaty → usunięcie kolumn z leakage → rekordy niemożliwe (0 gości) → błędne `adr`
# → uzupełnienie braków (`children` = 0, `country` = "unknown").

# %%
clean_df, log = clean(load_raw())
log["usunięto"] = -log["liczba_wierszy"].diff().fillna(0).astype(int)
log.to_csv(TABLES / "02_cleaning_log.csv", index=False)
print(log.to_string(index=False))
print(f"\nOdsetek anulowań po czyszczeniu: {clean_df[TARGET].mean():.3f}")

# %% [markdown]
# ## 2. Inżynieria cech
# `total_nights`, `total_guests`, `has_kids`, `has_agent`, `has_company`; `agent` jako kategoria;
# `company` (94% braków) zastąpione flagą; `arrival_date_year` pomijamy (model ma działać dla przyszłych lat).

# %%
df = add_features(clean_df)
print(df[["total_nights", "total_guests", "has_kids", "has_agent", "has_company"]].describe().T.round(2))

# %% [markdown]
# ## 3. Podział train / test (80/20, stratyfikowany)

# %%
X_train, X_test, y_train, y_test = load_dataset()
split = pd.DataFrame({
    "zbiór": ["train", "test"],
    "obserwacje": [len(X_train), len(X_test)],
    "% anulowanych": [y_train.mean() * 100, y_test.mean() * 100],
}).round(2)
split.to_csv(TABLES / "02_split.csv", index=False)
print(split.to_string(index=False))

# %% [markdown]
# ## 4. Pipeline przetwarzania
# * liczbowe: imputacja medianą + skalowanie (StandardScaler; inne skalery porównane w `03`)
# * kategoryczne: imputacja stałą + One-Hot Encoding, kategorie rzadsze niż 100 wystąpień łączone w „infrequent”
#
# Preprocessor jest dopasowywany **tylko na zbiorze treningowym** (wewnątrz Pipeline → brak wycieku w CV).

# %%
prep = build_preprocessor("standard")
Xt = prep.fit_transform(X_train)
feature_names = prep.get_feature_names_out()
print(f"Wymiar po przetworzeniu: {Xt.shape} (z {X_train.shape[1]} kolumn wejściowych)")

# %% [markdown]
# ## 5. Selekcja cech
# Dwie miary filtrujące: test ANOVA F (`f_classif`, używany w `SelectKBest` w pipeline)
# i informacja wzajemna (mutual information, liczona na próbie 20 tys. – wolniejsza).

# %%
F, _ = f_classif(Xt, y_train)
rng = np.random.default_rng(RANDOM_STATE)
idx = rng.choice(len(Xt), 20_000, replace=False)
mi = mutual_info_classif(Xt[idx], y_train.values[idx], random_state=RANDOM_STATE)
scores = pd.DataFrame({"cecha": feature_names, "F": F, "MI": mi}).fillna(0)
scores.sort_values("F", ascending=False).round(4).to_csv(TABLES / "02_feature_scores.csv", index=False)

fig, axes = plt.subplots(1, 2, figsize=(14, 6.5))
for ax, col, color, title in [(axes[0], "F", PALETTE[0], "ANOVA F"),
                              (axes[1], "MI", PALETTE[2], "Mutual information")]:
    top = scores.nlargest(20, col).iloc[::-1]
    ax.barh(top["cecha"], top[col], color=color, height=0.65)
    ax.set_title(f"Top 20 cech – {title}")
    ax.grid(axis="y", visible=False)
savefig(fig, "02_feature_selection")

common = set(scores.nlargest(30, "F")["cecha"]) & set(scores.nlargest(30, "MI")["cecha"])
print(f"Wspólne cechy w top-30 obu metod: {len(common)}/30")

# %% [markdown]
# ## 6. Redukcja wymiarowości – PCA

# %%
pca = PCA(random_state=RANDOM_STATE).fit(Xt)
cum = np.cumsum(pca.explained_variance_ratio_)
thresholds = {t: int(np.searchsorted(cum, t) + 1) for t in (0.80, 0.90, 0.95, 0.99)}
pd.Series(thresholds, name="liczba_komponentów").to_csv(TABLES / "02_pca_components.csv")
print("Liczba komponentów potrzebna do wyjaśnienia wariancji:", thresholds)

fig, axes = plt.subplots(1, 2, figsize=(14, 4.8))
ax = axes[0]
ax.plot(np.arange(1, len(cum) + 1), cum * 100, color=PALETTE[0])
for t, k in thresholds.items():
    ax.axhline(t * 100, color=TEXT_2, lw=0.8, ls=":")
    ax.plot(k, t * 100, "o", color=PALETTE[0], ms=6)
    ax.annotate(f"{t:.0%} → {k} komp.", (k, t * 100), xytext=(8, -12), textcoords="offset points",
                fontsize=9, color=TEXT)
ax.set_xlabel("liczba komponentów")
ax.set_ylabel("skumulowana wyjaśniona wariancja [%]")
ax.set_title(f"PCA – wyjaśniona wariancja ({Xt.shape[1]} cech wejściowych)")

ax = axes[1]
Z = pca.transform(Xt[idx[:6000]])[:, :2]
yy = y_train.values[idx[:6000]]
for c in (0, 1):
    m = yy == c
    ax.scatter(Z[m, 0], Z[m, 1], s=6, alpha=0.45, color=CLASS_COLORS[c], label=CLASS_LABELS[c],
               edgecolors="none")
ax.set_xlabel(f"PC1 ({pca.explained_variance_ratio_[0]:.1%})")
ax.set_ylabel(f"PC2 ({pca.explained_variance_ratio_[1]:.1%})")
ax.set_title("Rzut na dwie pierwsze składowe (próba 6 tys.)")
ax.legend(markerscale=3)
savefig(fig, "02_pca")

# %% [markdown]
# ## 7. Eksperyment: czy usuwanie duplikatów ma znaczenie?
# Ten sam model (HistGradientBoosting, 5-fold CV) na danych z duplikatami i bez nich.

# %%
rows = []
for drop in (False, True):
    X, y = split_xy(add_features(clean(load_raw(), drop_duplicates=drop)[0]))
    res = cv_evaluate(make_pipeline(HistGradientBoostingClassifier(random_state=RANDOM_STATE)), X, y,
                      scoring=["accuracy", "f1", "roc_auc"])
    rows.append({"dane": "bez duplikatów" if drop else "z duplikatami", "n": len(X),
                 "% anulowanych": round(y.mean() * 100, 1),
                 **{k: round(res[k], 4) for k in ("accuracy", "f1", "roc_auc")}})
dups = pd.DataFrame(rows)
dups.to_csv(TABLES / "02_duplicates_experiment.csv", index=False)
print(dups.to_string(index=False))

# %% [markdown]
# ## Wnioski
# * Po czyszczeniu zostaje ~87 tys. unikalnych rezerwacji (~27,5% anulowanych).
# * Po One-Hot Encoding powstaje ~160 cech; PCA potrzebuje dużo komponentów do 95% wariancji,
#   bo cechy binarne z OHE są słabo skorelowane – redukcja wymiaru może tracić informację (sprawdzone w `03`).
# * Z duplikatami wyniki CV są wyraźnie zawyżone (te same wiersze w foldzie uczącym i walidacyjnym)
#   – dlatego wszystkie dalsze eksperymenty robimy na danych bez duplikatów.
