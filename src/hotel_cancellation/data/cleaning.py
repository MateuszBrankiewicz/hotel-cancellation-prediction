"""Czyszczenie danych (laboratorium: przygotowanie danych)."""
from __future__ import annotations

import pandas as pd

from hotel_cancellation.config import ADR_MAX, LEAKAGE_COLS


class DataCleaner:
    """Zbiór metod czyszczących; każda zwraca nowy DataFrame."""

    @staticmethod
    def remove_duplicates(df: pd.DataFrame) -> pd.DataFrame:
        return df.drop_duplicates()

    @staticmethod
    def drop_columns(df: pd.DataFrame, columns: list[str]) -> pd.DataFrame:
        return df.drop(columns=[c for c in columns if c in df.columns])

    @staticmethod
    def iqr_bounds(s: pd.Series, threshold: float = 1.5) -> tuple[float, float]:
        q1, q3 = s.quantile([0.25, 0.75])
        iqr = q3 - q1
        return q1 - threshold * iqr, q3 + threshold * iqr

    @classmethod
    def outlier_mask(cls, df: pd.DataFrame, columns: list[str], threshold: float = 1.5) -> pd.Series:
        """True dla wierszy, które w którejkolwiek kolumnie wychodzą poza [Q1 − t·IQR, Q3 + t·IQR]."""
        mask = pd.Series(False, index=df.index)
        for c in columns:
            lo, hi = cls.iqr_bounds(df[c], threshold)
            mask |= (df[c] < lo) | (df[c] > hi)
        return mask

    @classmethod
    def remove_outliers(cls, df: pd.DataFrame, columns: list[str], threshold: float = 1.5) -> pd.DataFrame:
        return df[~cls.outlier_mask(df, columns, threshold)]

    @staticmethod
    def remove_invalid_records(df: pd.DataFrame) -> pd.DataFrame:
        """Rezerwacje bez gości oraz z ujemną lub nierealną ceną (adr)."""
        guests = df["adults"] + df["children"].fillna(0) + df["babies"]
        return df[(guests > 0) & (df["adr"] >= 0) & (df["adr"] <= ADR_MAX)]

    @staticmethod
    def handle_missing_values(df: pd.DataFrame) -> pd.DataFrame:
        """Braki z niewielkim udziałem: children -> 0, country -> 'unknown'.

        agent / company obsługiwane są w inżynierii cech (brak = osobna kategoria / flaga).
        """
        return df.assign(children=df["children"].fillna(0).astype(int),
                         country=df["country"].fillna("unknown"))

    @classmethod
    def clean(cls, df: pd.DataFrame, drop_duplicates: bool = True) -> tuple[pd.DataFrame, pd.DataFrame]:
        """Pełne czyszczenie. Zwraca (dane, log liczby wierszy po każdym kroku)."""
        log = [("dane surowe", len(df))]
        if drop_duplicates:
            df = cls.remove_duplicates(df)
            log.append(("usunięcie duplikatów", len(df)))
        df = cls.drop_columns(df, LEAKAGE_COLS)
        df = cls.remove_invalid_records(df)
        log.append(("usunięcie rekordów niemożliwych (0 gości, błędne adr)", len(df)))
        df = cls.handle_missing_values(df)
        log = pd.DataFrame(log, columns=["krok", "liczba_wierszy"])
        log["usunięto"] = -log["liczba_wierszy"].diff().fillna(0).astype(int)
        return df.reset_index(drop=True), log
