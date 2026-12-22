# %% [markdown]
# # 01 · Eksploracyjna analiza danych (EDA)
# Zbiór **Hotel Booking Demand** (Antonio, Almeida, Nunes, 2019) – rezerwacje dwóch hoteli w Portugalii
# (City Hotel w Lizbonie, Resort Hotel w Algarve), przyjazdy 07.2015 – 08.2017.
# **Problem:** klasyfikacja binarna – czy rezerwacja zostanie anulowana (`is_canceled`).

# %%
import sys
from pathlib import Path

_here = Path(__file__).resolve().parent if "__file__" in globals() else Path.cwd()
ROOT = next(p for p in [_here, *_here.parents] if (p / "src").is_dir())
sys.path.insert(0, str(ROOT))

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from scipy.stats import chi2_contingency

from src.config import MONTHS, TABLES, TARGET
from src.data import load_raw
from src.viz import (CLASS_COLORS, CLASS_LABELS, DIV_CMAP, NEUTRAL, PALETTE, TEXT, TEXT_2,
                     savefig, set_style)

set_style()
pd.set_option("display.width", 160)
pd.set_option("display.max_columns", 40)

df = load_raw()

# %% [markdown]
# ## 1. Opis zbioru

# %%
print(f"Obserwacje: {df.shape[0]:,}   Kolumny: {df.shape[1]}")

columns = pd.DataFrame({
    "typ": df.dtypes.astype(str),
    "unikalne": df.nunique(),
    "braki": df.isna().sum(),
    "przykład": df.iloc[0],
})
columns["rodzaj"] = np.where(df.dtypes.apply(pd.api.types.is_numeric_dtype), "liczbowa", "kategoryczna")
columns.to_csv(TABLES / "01_columns.csv")
print(columns)
print("\nLiczba cech wg rodzaju (bez targetu):")
print(columns.drop(index=TARGET)["rodzaj"].value_counts())

balance = df[TARGET].value_counts().rename(index=CLASS_LABELS)
print("\nRozkład klasy docelowej:\n", balance, "\n", (balance / len(df)).round(3))

# %% [markdown]
# ## 2. Statystyki opisowe

# %%
desc = df.describe().T
desc["skew"] = df.select_dtypes("number").skew()
desc.round(2).to_csv(TABLES / "01_describe_numeric.csv")
print(desc.round(2))

desc_cat = df.select_dtypes(exclude="number").describe().T
desc_cat.to_csv(TABLES / "01_describe_categorical.csv")
print(desc_cat)

# %% [markdown]
# ## 3. Brakujące wartości i duplikaty

# %%
missing = df.isna().sum()
missing = missing[missing > 0].sort_values()
missing_pct = (missing / len(df) * 100).round(2)
print(pd.DataFrame({"braki": missing, "%": missing_pct}))

n_dup = df.duplicated().sum()
print(f"\nDuplikaty: {n_dup:,} ({n_dup / len(df):.1%})")
print("Odsetek anulowań wśród duplikatów:", round(df[df.duplicated(keep=False)][TARGET].mean(), 3))

fig, ax = plt.subplots(figsize=(6, 2.6))
ax.barh(missing_pct.index, missing_pct.values, color=PALETTE[0], height=0.55)
for i, v in enumerate(missing_pct.values):
    ax.text(v + 1, i, f"{v:.2f}%", va="center", fontsize=9, color=TEXT)
ax.set_xlim(0, 110)
ax.set_xlabel("% brakujących wartości")
ax.set_title("Brakujące wartości")
ax.grid(axis="y", visible=False)
savefig(fig, "01_missing_values")

# %% [markdown]
# ## 4. Wizualizacje

# %%
# Rozkład klasy docelowej
fig, ax = plt.subplots(figsize=(5, 3))
counts = df[TARGET].value_counts().sort_index()
ax.bar([CLASS_LABELS[i] for i in counts.index], counts.values,
       color=[CLASS_COLORS[i] for i in counts.index], width=0.55)
for i, v in enumerate(counts.values):
    ax.text(i, v + 1200, f"{v:,}\n({v / len(df):.1%})", ha="center", fontsize=9, color=TEXT)
ax.set_ylim(0, counts.max() * 1.2)
ax.set_ylabel("liczba rezerwacji")
ax.set_title("Rozkład klasy docelowej")
ax.grid(axis="x", visible=False)
savefig(fig, "01_target_distribution")

# %%
# Odsetek anulowań w podziale na wybrane cechy kategoryczne
def cancel_rate(col, order=None, top=None):
    g = df.groupby(col)[TARGET].agg(["mean", "size"])
    if top:
        g = g.sort_values("size", ascending=False).head(top)
    if order:
        g = g.reindex(order)
    return g

overall = df[TARGET].mean()
panels = [
    ("hotel", None, None),
    ("deposit_type", None, None),
    ("market_segment", None, None),
    ("customer_type", None, None),
    ("country", None, 10),
    ("arrival_date_month", MONTHS, None),
]
fig, axes = plt.subplots(2, 3, figsize=(14, 7.5))
for ax, (col, order, top) in zip(axes.flat, panels):
    g = cancel_rate(col, order, top)
    if order is None:
        g = g.sort_values("mean")
    ax.barh(g.index.astype(str), g["mean"] * 100, color=PALETTE[1], height=0.6)
    ax.axvline(overall * 100, color=TEXT_2, ls="--", lw=1)
    for i, (m, n) in enumerate(zip(g["mean"], g["size"])):
        ax.text(m * 100 + 1.5, i, f"{m:.0%}  (n={n:,})", va="center", fontsize=8, color=TEXT)
    ax.set_xlim(0, 125)
    ax.set_title(col + (f" (top {top})" if top else ""))
    ax.set_xlabel("% anulowanych")
    ax.grid(axis="y", visible=False)
fig.suptitle(f"Odsetek anulowań wg cech kategorycznych (linia przerywana = średnia {overall:.0%})",
             x=0.01, ha="left", fontsize=13, fontweight="bold")
savefig(fig, "01_cancel_rate_by_category")

# %%
# Rozkłady kluczowych cech liczbowych w podziale na klasę
features = ["lead_time", "adr", "total_of_special_requests", "booking_changes",
            "previous_cancellations", "required_car_parking_spaces"]
fig, axes = plt.subplots(2, 3, figsize=(14, 7))
for ax, col in zip(axes.flat, features):
    upper = df[col].quantile(0.99)
    discrete = df[col].nunique() <= 10 or col in ("previous_cancellations", "booking_changes")
    for cls in (0, 1):
        vals = df.loc[df[TARGET] == cls, col].clip(upper=upper)
        if discrete:
            share = vals.value_counts(normalize=True).sort_index()
            offset = -0.2 if cls == 0 else 0.2
            ax.bar(share.index + offset, share.values * 100, width=0.38,
                   color=CLASS_COLORS[cls], label=CLASS_LABELS[cls])
        else:
            ax.hist(vals, bins=50, density=True, histtype="stepfilled", alpha=0.45,
                    color=CLASS_COLORS[cls], label=CLASS_LABELS[cls])
    if discrete:
        ax.set_xticks(range(int(upper) + 1))
    ax.set_title(col + (f" (≥{int(upper)} zgrupowane)" if discrete and upper < df[col].max() else ""))
    ax.set_ylabel("% rezerwacji" if discrete else "gęstość")
    ax.grid(axis="x", visible=False)
axes.flat[0].legend()
fig.suptitle("Rozkłady cech liczbowych wg klasy (obcięte na 99. percentylu)",
             x=0.01, ha="left", fontsize=13, fontweight="bold")
savefig(fig, "01_numeric_distributions")

# %%
# Liczba rezerwacji i odsetek anulowań w czasie
ts = (df.assign(date=pd.to_datetime(df["arrival_date_year"].astype(str) + "-" + df["arrival_date_month"] + "-01"))
        .groupby(["date", "hotel"])[TARGET].agg(["mean", "size"]).reset_index())
fig, axes = plt.subplots(1, 2, figsize=(14, 4))
for i, (hotel, g) in enumerate(ts.groupby("hotel")):
    axes[0].plot(g["date"], g["size"], color=PALETTE[i], label=hotel)
    axes[1].plot(g["date"], g["mean"] * 100, color=PALETTE[i], label=hotel)
axes[0].set_title("Liczba rezerwacji wg miesiąca przyjazdu")
axes[1].set_title("Odsetek anulowań wg miesiąca przyjazdu")
axes[1].set_ylabel("% anulowanych")
axes[0].legend()
savefig(fig, "01_time_series")

# %% [markdown]
# ## 5. Zależności między cechami

# %%
num = df.select_dtypes("number").drop(columns=["agent", "company"])  # ID-ki, nie liczby
corr = num.corr()
fig, ax = plt.subplots(figsize=(12, 10))
sns.heatmap(corr, cmap=DIV_CMAP, center=0, vmin=-1, vmax=1, annot=True, fmt=".1f",
            annot_kws={"size": 7}, linewidths=0.5, linecolor="white", square=True,
            cbar_kws={"shrink": 0.7, "label": "korelacja Pearsona"}, ax=ax)
ax.set_title("Macierz korelacji cech liczbowych")
ax.grid(False)
savefig(fig, "01_correlation_matrix")

pairs = (corr.where(np.triu(np.ones(corr.shape, dtype=bool), k=1)).stack()
             .rename("r").reset_index().assign(abs_r=lambda d: d["r"].abs())
             .sort_values("abs_r", ascending=False))
print("Najsilniej skorelowane pary cech:\n", pairs.head(8).round(3).to_string(index=False))

# %%
# Siła związku każdej cechy z targetem:
# liczbowe -> |korelacja Pearsona| (point-biserial), kategoryczne -> V Craméra
def cramers_v(x, y):
    table = pd.crosstab(x, y)
    chi2 = chi2_contingency(table, correction=False)[0]
    n = table.values.sum()
    return np.sqrt(chi2 / (n * (min(table.shape) - 1)))

leak = ["reservation_status", "reservation_status_date"]
assoc_num = num.drop(columns=TARGET).corrwith(num[TARGET]).abs()
cat_cols = [c for c in df.select_dtypes(exclude="number").columns if c not in leak] + ["agent", "company"]
assoc_cat = pd.Series({c: cramers_v(df[c].astype(str).fillna("NA"), df[TARGET]) for c in cat_cols})
assoc = pd.concat([assoc_num.rename("siła").to_frame().assign(miara="|r Pearsona|"),
                   assoc_cat.rename("siła").to_frame().assign(miara="V Craméra")]).sort_values("siła")
assoc.round(3).to_csv(TABLES / "01_target_association.csv")

fig, ax = plt.subplots(figsize=(8, 9))
colors = [PALETTE[0] if m == "|r Pearsona|" else PALETTE[2] for m in assoc["miara"]]
ax.barh(assoc.index, assoc["siła"], color=colors, height=0.65)
ax.set_xlabel("siła związku z is_canceled")
ax.set_title("Związek cech ze zmienną docelową")
ax.grid(axis="y", visible=False)
from matplotlib.patches import Patch
ax.legend(handles=[Patch(color=PALETTE[0], label="liczbowa: |r Pearsona|"),
                   Patch(color=PALETTE[2], label="kategoryczna: V Craméra")], loc="lower right")
savefig(fig, "01_target_association")

# %% [markdown]
# ## 6. Obserwacje odstające

# %%
out_cols = ["lead_time", "adr", "stays_in_weekend_nights", "stays_in_week_nights", "adults",
            "children", "babies", "booking_changes", "days_in_waiting_list", "previous_cancellations"]
rows = []
for c in out_cols:
    s = df[c].dropna()
    q1, q3 = s.quantile([0.25, 0.75])
    iqr = q3 - q1
    lo, hi = q1 - 1.5 * iqr, q3 + 1.5 * iqr
    z = (s - s.mean()) / s.std()
    rows.append({"cecha": c, "min": s.min(), "max": s.max(), "granica_IQR_dolna": lo,
                 "granica_IQR_górna": hi, "outliery_IQR": int(((s < lo) | (s > hi)).sum()),
                 "outliery_IQR_%": round(((s < lo) | (s > hi)).mean() * 100, 2),
                 "outliery_|z|>3": int((z.abs() > 3).sum())})
outliers = pd.DataFrame(rows)
outliers.to_csv(TABLES / "01_outliers.csv", index=False)
print(outliers.to_string(index=False))

print("\nRekordy niemożliwe / podejrzane:")
print("  adr < 0:", (df["adr"] < 0).sum(), "  adr > 1000:", (df["adr"] > 1000).sum(),
      "(max =", df["adr"].max(), ")")
print("  0 gości:", ((df["adults"] + df["children"].fillna(0) + df["babies"]) == 0).sum())
print("  0 nocy:", ((df["stays_in_weekend_nights"] + df["stays_in_week_nights"]) == 0).sum())

fig, axes = plt.subplots(1, 4, figsize=(14, 3.8))
for ax, col in zip(axes, ["lead_time", "adr", "stays_in_week_nights", "days_in_waiting_list"]):
    data = [df.loc[df[TARGET] == c, col] for c in (0, 1)]
    bp = ax.boxplot(data, tick_labels=[CLASS_LABELS[0], CLASS_LABELS[1]], patch_artist=True,
                    widths=0.5, flierprops={"marker": "o", "markersize": 2, "alpha": 0.3,
                                            "markerfacecolor": NEUTRAL, "markeredgecolor": "none"},
                    medianprops={"color": TEXT})
    for patch, c in zip(bp["boxes"], (0, 1)):
        patch.set_facecolor(CLASS_COLORS[c])
        patch.set_alpha(0.6)
    ax.set_title(col)
    ax.grid(axis="x", visible=False)
fig.suptitle("Obserwacje odstające – wykresy pudełkowe wg klasy",
             x=0.01, ha="left", fontsize=13, fontweight="bold")
savefig(fig, "01_outliers_boxplots")

# %% [markdown]
# ## 7. Data leakage
# `reservation_status` (Check-Out / Canceled / No-Show) jest ustalany **po** fakcie i jednoznacznie wyznacza target.

# %%
leak_table = pd.crosstab(df["reservation_status"], df[TARGET].rename(index=CLASS_LABELS))
leak_table.to_csv(TABLES / "01_leakage.csv")
print(leak_table)
print("\nassigned_room_type != reserved_room_type -> % anulowań:")
print(df.groupby(df["assigned_room_type"] != df["reserved_room_type"])[TARGET].mean().round(3))

# %% [markdown]
# ## Wnioski z EDA
# * ~37% rezerwacji anulowanych w danych surowych – klasy umiarkowanie niezbalansowane.
# * 27% wierszy to duplikaty (brak ID rezerwacji – najpewniej rezerwacje grupowe). Pozostawione trafiłyby
#   jednocześnie do zbioru uczącego i testowego i zawyżyły wyniki → usuwamy.
# * Braki: `company` (94%) → tylko flaga `has_company`; `agent` (14%) → kategoria „brak”; `country`, `children` – nieliczne.
# * Najsilniejsze sygnały: `deposit_type` (Non Refund ≈ 99% anulowań – anomalia znana z literatury),
#   `country`, `lead_time`, `total_of_special_requests`, `required_car_parking_spaces`, `market_segment`.
# * Outliery: `adr` < 0 i jedna wartość 5400 (błędy) → usuwamy; długie `lead_time` i pobyty są realne → zostają
#   (porównamy też RobustScaler).
# * `reservation_status`, `reservation_status_date`, `assigned_room_type` → leakage, usuwamy.
