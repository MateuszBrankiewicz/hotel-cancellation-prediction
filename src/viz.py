"""Wspólny styl wykresów i zapis do reports/figures."""
import sys

import matplotlib

INTERACTIVE = "ipykernel" in sys.modules or hasattr(sys, "ps1")
if not INTERACTIVE:
    matplotlib.use("Agg")

import matplotlib.pyplot as plt  # noqa: E402

from src.config import FIGURES  # noqa: E402

# Paleta kategoryczna (stała kolejność, walidowana pod kątem daltonizmu)
PALETTE = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"]
TEXT = "#191919"
TEXT_2 = "#666666"
GRID = "#e8e8e8"
NEUTRAL = "#b0b0b0"

# Klasy: 0 = nieanulowana, 1 = anulowana – zawsze te same kolory
CLASS_COLORS = {0: PALETTE[0], 1: PALETTE[1]}
CLASS_LABELS = {0: "nieanulowana", 1: "anulowana"}

SEQ_CMAP = "Blues"
DIV_CMAP = "RdBu_r"  # niebieski <-> czerwony, neutralny środek


def set_style():
    plt.rcParams.update({
        "figure.dpi": 110,
        "savefig.dpi": 150,
        "figure.facecolor": "white",
        "axes.facecolor": "white",
        "axes.edgecolor": NEUTRAL,
        "axes.labelcolor": TEXT,
        "axes.titlesize": 12,
        "axes.titleweight": "bold",
        "axes.titlelocation": "left",
        "axes.labelsize": 10,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "axes.axisbelow": True,
        "grid.color": GRID,
        "grid.linewidth": 0.8,
        "xtick.color": TEXT_2,
        "ytick.color": TEXT_2,
        "xtick.labelsize": 9,
        "ytick.labelsize": 9,
        "legend.frameon": False,
        "legend.fontsize": 9,
        "lines.linewidth": 2,
        "axes.prop_cycle": matplotlib.cycler(color=PALETTE),
        "font.family": "DejaVu Sans",
    })


def savefig(fig, name: str):
    """Zapisuje wykres; w trybie interaktywnym zostawia go do wyświetlenia."""
    fig.tight_layout()
    fig.savefig(FIGURES / f"{name}.png", bbox_inches="tight")
    if not INTERACTIVE:
        plt.close(fig)


def plot_mlp_sweeps(sweep_df):
    """Wpływ parametrów MLP: jeden panel na parametr (dane z 04_mlp_sweeps.csv)."""
    import numpy as np

    groups = list(sweep_df.groupby("parametr", sort=False))
    fig, axes = plt.subplots(2, 3, figsize=(15, 8.4))
    for ax, (param, df) in zip(axes.flat, groups):
        df = df.reset_index(drop=True)
        x = np.arange(len(df))
        ax.plot(x, df["train_roc_auc"], "o--", color=NEUTRAL, ms=6, label="ROC AUC (zbiór uczący)")
        ax.plot(x, df["roc_auc"], "o-", color=PALETTE[0], ms=7, label="ROC AUC (walidacja)")
        ax.plot(x, df["f1"], "s-", color=PALETTE[1], ms=7, label="F1 (walidacja)")
        best = df["roc_auc"].idxmax()
        ax.plot(best, df.loc[best, "roc_auc"], "o", ms=13, mfc="none", mec=TEXT, mew=1.5,
                label="wybrana wartość")
        ax.set_xticks(x, df["wartość"].astype(str), rotation=30 if param == "hidden_layer_sizes" else 0,
                      fontsize=8)
        ax.set_title(param)
        ax.grid(axis="x", visible=False)
    for ax in axes.flat[len(groups):]:
        ax.set_visible(False)
    handles, labels = axes.flat[0].get_legend_handles_labels()
    fig.suptitle("MLP – wpływ parametrów (zbiór walidacyjny)", x=0.01, ha="left", y=0.995,
                 fontsize=13, fontweight="bold")
    fig.legend(handles, labels, loc="upper left", bbox_to_anchor=(0.01, 0.965), ncols=4, fontsize=9)
    fig.tight_layout(rect=(0, 0, 1, 0.955))
    fig.savefig(FIGURES / "04_mlp_parameter_sweeps.png", bbox_inches="tight")
    if not INTERACTIVE:
        plt.close(fig)
