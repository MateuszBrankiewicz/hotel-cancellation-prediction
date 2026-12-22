"""Wspólne narzędzia etapów: nagłówki, zapis tabel."""
from __future__ import annotations

import pandas as pd

from hotel_cancellation.config import TABLES, ensure_dirs

pd.set_option("display.width", 160)
pd.set_option("display.max_columns", 30)


def section(title: str) -> None:
    print(f"\n── {title} " + "─" * max(0, 76 - len(title)))


def save_table(df: pd.DataFrame | pd.Series, name: str, index: bool = True, show: bool = True) -> None:
    ensure_dirs()
    df.round(4).to_csv(TABLES / f"{name}.csv", index=index)
    if show:
        print(df.round(4).to_string(index=index))
