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
