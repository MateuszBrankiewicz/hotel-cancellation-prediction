"""Etap 1 – eksploracyjna analiza danych (EDA).

Opis zbioru, statystyki opisowe, braki i duplikaty, wizualizacje, zależności między cechami
(korelacja, informacja wzajemna), obserwacje odstające (IQR, Isolation Forest, LOF), data leakage.
"""
from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from matplotlib.patches import Patch
from sklearn.ensemble import IsolationForest
from sklearn.feature_selection import mutual_info_classif
from sklearn.neighbors import LocalOutlierFactor
from sklearn.preprocessing import LabelEncoder, StandardScaler

from hotel_cancellation.config import MONTHS, RANDOM_STATE, TARGET
from hotel_cancellation.data import DataCleaner, load_raw
from hotel_cancellation.experiments._common import save_table, section
from hotel_cancellation.visualization import (
    CLASS_COLORS,
    CLASS_LABELS,
    DIV_CMAP,
    NEUTRAL,
    PALETTE,
    TEXT,
    TEXT_2,
    savefig,
    set_style,
    suptitle,
)

LEAK = ["reservation_status", "reservation_status_date"]
ID_COLS = ["agent", "company"]  # liczbowe identyfikatory, nie wielkości


def describe_dataset(df: pd.DataFrame) -> None:
    section("1. Opis zbioru")
    print(f"Obserwacje: {df.shape[0]:,}   Kolumny: {df.shape[1]}")
    cols = pd.DataFrame({"typ": df.dtypes.astype(str), "unikalne": df.nunique(),
                         "braki": df.isna().sum(), "przykład": df.iloc[0]})
    cols["rodzaj"] = np.where(df.dtypes.apply(pd.api.types.is_numeric_dtype) & ~cols.index.isin(ID_COLS),
                              "liczbowa", "kategoryczna")
    save_table(cols, "01_columns", show=False)
    print(cols.drop(index=TARGET)["rodzaj"].value_counts().to_string())
    balance = df[TARGET].value_counts().rename(index=CLASS_LABELS)
    print("Klasa docelowa:", (balance / len(df)).round(3).to_dict())

    section("2. Statystyki opisowe")
    desc = df.drop(columns=ID_COLS).describe().T
    desc["skew"] = df.drop(columns=ID_COLS).select_dtypes("number").skew()
    save_table(desc, "01_describe_numeric")
    save_table(df.select_dtypes(exclude="number").describe().T, "01_describe_categorical", show=False)


def missing_and_duplicates(df: pd.DataFrame) -> None:
    section("3. Brakujące wartości i duplikaty")
    missing = df.isna().sum()
    missing = missing[missing > 0].sort_values()
    pct = (missing / len(df) * 100).round(2)
    save_table(pd.DataFrame({"braki": missing, "%": pct}), "01_missing")
    n_dup = df.duplicated().sum()
    print(f"Duplikaty: {n_dup:,} ({n_dup / len(df):.1%}); "
          f"% anulowań wśród zduplikowanych: {df[df.duplicated(keep=False)][TARGET].mean():.1%}")

    fig, ax = plt.subplots(figsize=(6, 2.6))
    ax.barh(pct.index, pct.values, color=PALETTE[0], height=0.55)
    for i, v in enumerate(pct.values):
        ax.text(v + 1, i, f"{v:.2f}%", va="center", fontsize=9, color=TEXT)
    ax.set(xlim=(0, 110), xlabel="% brakujących wartości", title="Brakujące wartości")
    ax.grid(axis="y", visible=False)
    savefig(fig, "01_missing_values")


def visualizations(df: pd.DataFrame) -> None:
    section("4. Wizualizacje")
    fig, ax = plt.subplots(figsize=(5, 3))
    counts = df[TARGET].value_counts().sort_index()
    ax.bar([CLASS_LABELS[i] for i in counts.index], counts.values,
           color=[CLASS_COLORS[i] for i in counts.index], width=0.55)
    for i, v in enumerate(counts.values):
        ax.text(i, v + 1200, f"{v:,}\n({v / len(df):.1%})", ha="center", fontsize=9, color=TEXT)
    ax.set(ylim=(0, counts.max() * 1.2), ylabel="liczba rezerwacji", title="Rozkład klasy docelowej")
    ax.grid(axis="x", visible=False)
    savefig(fig, "01_target_distribution")

    overall = df[TARGET].mean()
    panels = [("hotel", None, None), ("deposit_type", None, None), ("market_segment", None, None),
              ("customer_type", None, None), ("country", None, 10), ("arrival_date_month", MONTHS, None)]
    fig, axes = plt.subplots(2, 3, figsize=(14, 7.5))
    for ax, (col, order, top) in zip(axes.flat, panels):
        g = df.groupby(col)[TARGET].agg(["mean", "size"])
        if top:
            g = g.sort_values("size", ascending=False).head(top)
        g = g.reindex(order) if order else g.sort_values("mean")
        ax.barh(g.index.astype(str), g["mean"] * 100, color=PALETTE[1], height=0.6)
        ax.axvline(overall * 100, color=TEXT_2, ls="--", lw=1)
        for i, (m, n) in enumerate(zip(g["mean"], g["size"])):
            ax.text(m * 100 + 1.5, i, f"{m:.0%}  (n={n:,})", va="center", fontsize=8, color=TEXT)
        ax.set(xlim=(0, 125), xlabel="% anulowanych", title=col + (f" (top {top})" if top else ""))
        ax.grid(axis="y", visible=False)
    suptitle(fig, f"Odsetek anulowań wg cech kategorycznych (linia przerywana = średnia {overall:.0%})")
    savefig(fig, "01_cancel_rate_by_category")

    features = ["lead_time", "adr", "total_of_special_requests", "booking_changes",
                "previous_cancellations", "required_car_parking_spaces"]
    fig, axes = plt.subplots(2, 3, figsize=(14, 7))
    for ax, col in zip(axes.flat, features):
        upper = df[col].quantile(0.99)
        discrete = col not in ("lead_time", "adr")
        for cls in (0, 1):
            vals = df.loc[df[TARGET] == cls, col].clip(upper=upper)
            if discrete:
                share = vals.value_counts(normalize=True).sort_index()
                ax.bar(share.index + (-0.2 if cls == 0 else 0.2), share.values * 100, width=0.38,
                       color=CLASS_COLORS[cls], label=CLASS_LABELS[cls])
            else:
                ax.hist(vals, bins=50, density=True, histtype="stepfilled", alpha=0.45,
                        color=CLASS_COLORS[cls], label=CLASS_LABELS[cls])
        if discrete:
            ax.set_xticks(range(int(upper) + 1))
        grouped = discrete and upper < df[col].max()
        ax.set_title(col + (f" (≥{int(upper)} zgrupowane)" if grouped else ""))
        ax.set_ylabel("% rezerwacji" if discrete else "gęstość")
        ax.grid(axis="x", visible=False)
    axes.flat[0].legend()
    suptitle(fig, "Rozkłady cech liczbowych wg klasy (obcięte na 99. percentylu)")
    savefig(fig, "01_numeric_distributions")

    date = pd.to_datetime(df["arrival_date_year"].astype(str) + "-" + df["arrival_date_month"] + "-01")
    ts = df.assign(date=date).groupby(["date", "hotel"])[TARGET].agg(["mean", "size"]).reset_index()
    fig, axes = plt.subplots(1, 2, figsize=(14, 4))
    for i, (hotel, g) in enumerate(ts.groupby("hotel")):
        axes[0].plot(g["date"], g["size"], color=PALETTE[i], label=hotel)
        axes[1].plot(g["date"], g["mean"] * 100, color=PALETTE[i], label=hotel)
    axes[0].set_title("Liczba rezerwacji wg miesiąca przyjazdu")
    axes[1].set(title="Odsetek anulowań wg miesiąca przyjazdu", ylabel="% anulowanych")
    axes[0].legend()
    savefig(fig, "01_time_series")


def feature_relationships(df: pd.DataFrame) -> None:
    section("5. Zależności między cechami")
    num = df.select_dtypes("number").drop(columns=ID_COLS)
    corr = num.corr()
    fig, ax = plt.subplots(figsize=(12, 10))
    sns.heatmap(corr, cmap=DIV_CMAP, center=0, vmin=-1, vmax=1, annot=True, fmt=".1f",
                annot_kws={"size": 7}, linewidths=0.5, linecolor="white", square=True,
                cbar_kws={"shrink": 0.7, "label": "korelacja Pearsona"}, ax=ax)
    ax.set_title("Macierz korelacji cech liczbowych")
    ax.grid(False)
    savefig(fig, "01_correlation_matrix")

    pairs = (corr.where(np.triu(np.ones(corr.shape, dtype=bool), k=1)).stack().rename("r").reset_index()
             .assign(abs_r=lambda d: d["r"].abs()).sort_values("abs_r", ascending=False))
    pairs.columns = ["cecha_1", "cecha_2", "r", "|r|"]
    print("Najsilniej skorelowane pary cech:")
    save_table(pairs.head(8), "01_top_correlated_pairs", index=False)

    # Związek z targetem: |r Pearsona| dla liczbowych, informacja wzajemna dla wszystkich cech
    cat_cols = [c for c in df.select_dtypes(exclude="number").columns if c not in LEAK] + ID_COLS
    data = df.drop(columns=LEAK + [TARGET]).copy()
    for c in cat_cols:
        data[c] = LabelEncoder().fit_transform(data[c].astype(str))
    data = data.fillna(0)
    sample = data.sample(30_000, random_state=RANDOM_STATE)
    discrete = [c in cat_cols or df[c].nunique() <= 30 for c in data.columns]
    mi = mutual_info_classif(sample, df.loc[sample.index, TARGET], discrete_features=discrete,
                             random_state=RANDOM_STATE)
    assoc = pd.DataFrame({"MI": mi, "|r Pearsona|": num.drop(columns=TARGET).corrwith(num[TARGET])
                          .abs().reindex(data.columns)}, index=data.columns).sort_values("MI")
    save_table(assoc.sort_values("MI", ascending=False), "01_target_association", show=False)

    fig, axes = plt.subplots(1, 2, figsize=(13, 8.5), sharey=True)
    colors = [PALETTE[2] if c in cat_cols else PALETTE[0] for c in assoc.index]
    axes[0].barh(assoc.index, assoc["MI"], color=colors, height=0.65)
    axes[0].set(title="Informacja wzajemna z is_canceled", xlabel="mutual information")
    axes[1].barh(assoc.index, assoc["|r Pearsona|"].fillna(0), color=PALETTE[0], height=0.65)
    axes[1].set(title="|korelacja Pearsona| z is_canceled", xlabel="|r| (tylko cechy liczbowe)")
    for ax in axes:
        ax.grid(axis="y", visible=False)
    axes[0].legend(handles=[Patch(color=PALETTE[0], label="liczbowa"),
                            Patch(color=PALETTE[2], label="kategoryczna")], loc="lower right")
    savefig(fig, "01_target_association")


def outliers(df: pd.DataFrame) -> None:
    section("6. Obserwacje odstające")
    cols = ["lead_time", "adr", "stays_in_weekend_nights", "stays_in_week_nights", "adults",
            "children", "babies", "booking_changes", "days_in_waiting_list", "previous_cancellations"]
    rows = []
    for c in cols:
        s = df[c].dropna()
        lo, hi = DataCleaner.iqr_bounds(s)
        out = (s < lo) | (s > hi)
        rows.append({"cecha": c, "min": s.min(), "max": s.max(), "granica_dolna": lo, "granica_górna": hi,
                     "outliery_IQR": int(out.sum()), "outliery_%": out.mean() * 100,
                     "% anulowań wśród outlierów": df.loc[out[out].index, TARGET].mean() * 100})
    save_table(pd.DataFrame(rows), "01_outliers_iqr", index=False)
    guests = df["adults"] + df["children"].fillna(0) + df["babies"]
    print(f"Rekordy niemożliwe: adr<0: {(df['adr'] < 0).sum()}, adr>1000: {(df['adr'] > 1000).sum()} "
          f"(max {df['adr'].max()}), 0 gości: {(guests == 0).sum()}")

    fig, axes = plt.subplots(1, 4, figsize=(14, 3.8))
    for ax, col in zip(axes, ["lead_time", "adr", "stays_in_week_nights", "days_in_waiting_list"]):
        bp = ax.boxplot([df.loc[df[TARGET] == c, col] for c in (0, 1)],
                        tick_labels=[CLASS_LABELS[0], CLASS_LABELS[1]], patch_artist=True, widths=0.5,
                        flierprops={"marker": "o", "markersize": 2, "alpha": 0.3,
                                    "markerfacecolor": NEUTRAL, "markeredgecolor": "none"},
                        medianprops={"color": TEXT})
        for patch, c in zip(bp["boxes"], (0, 1)):
            patch.set_facecolor(CLASS_COLORS[c])
            patch.set_alpha(0.6)
        ax.set_title(col)
        ax.grid(axis="x", visible=False)
    suptitle(fig, "Obserwacje odstające – wykresy pudełkowe wg klasy")
    savefig(fig, "01_outliers_boxplots")

    # Wielowymiarowe wykrywanie anomalii (laboratorium: wykrywanie anomalii)
    cont = ["lead_time", "adr", "stays_in_weekend_nights", "stays_in_week_nights", "adults",
            "children", "booking_changes", "days_in_waiting_list", "total_of_special_requests"]
    clean = df.dropna(subset=cont).sample(40_000, random_state=RANDOM_STATE)
    Z = StandardScaler().fit_transform(clean[cont])
    detectors = {
        "Isolation Forest": IsolationForest(contamination=0.02, random_state=RANDOM_STATE, n_jobs=-1),
        "Local Outlier Factor": LocalOutlierFactor(n_neighbors=35, contamination=0.02, n_jobs=-1),
    }
    rows, flags = [], {}
    for name, det in detectors.items():
        flags[name] = det.fit_predict(Z) == -1
        rows.append({"metoda": name, "anomalie": int(flags[name].sum()),
                     "% anulowań wśród anomalii": clean.loc[flags[name], TARGET].mean() * 100,
                     "% anulowań wśród pozostałych": clean.loc[~flags[name], TARGET].mean() * 100})
    print("Wielowymiarowe anomalie (próba 40 tys., contamination = 2%):")
    anomalies = pd.DataFrame(rows)
    anomalies["zgodność obu metod"] = (flags["Isolation Forest"] & flags["Local Outlier Factor"]).sum()
    save_table(anomalies, "01_anomaly_detection", index=False)

    fig, ax = plt.subplots(figsize=(7, 4.5))
    ax.scatter(clean["lead_time"][~flags["Isolation Forest"]], clean["adr"][~flags["Isolation Forest"]],
               s=4, color=NEUTRAL, alpha=0.3, edgecolors="none", label="typowe")
    ax.scatter(clean["lead_time"][flags["Isolation Forest"]], clean["adr"][flags["Isolation Forest"]],
               s=10, color=PALETTE[7], alpha=0.8, edgecolors="none", label="anomalia (Isolation Forest)")
    ax.set(xlabel="lead_time [dni]", ylabel="adr [€/noc]", ylim=(-5, 450),
           title="Anomalie wielowymiarowe – Isolation Forest (2%)")
    ax.legend(markerscale=2.5)
    savefig(fig, "01_anomalies_isolation_forest")


def leakage(df: pd.DataFrame) -> None:
    section("7. Data leakage")
    save_table(pd.crosstab(df["reservation_status"], df[TARGET].rename(index=CLASS_LABELS)), "01_leakage")
    changed = df["assigned_room_type"] != df["reserved_room_type"]
    print("% anulowań gdy przydzielono inny pokój niż zarezerwowany:",
          df.groupby(changed)[TARGET].mean().round(3).to_dict())


def run() -> None:
    set_style()
    df = load_raw()
    describe_dataset(df)
    missing_and_duplicates(df)
    visualizations(df)
    feature_relationships(df)
    outliers(df)
    leakage(df)
