"""Inżynieria cech."""
import pandas as pd

from hotel_cancellation.config import CAT_COLS


def add_features(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df["total_nights"] = df["stays_in_weekend_nights"] + df["stays_in_week_nights"]
    df["total_guests"] = df["adults"] + df["children"] + df["babies"]
    df["has_kids"] = ((df["children"] + df["babies"]) > 0).astype(int)
    df["has_agent"] = df["agent"].notna().astype(int)
    df["has_company"] = df["company"].notna().astype(int)
    # numer agenta to identyfikator -> kategoria ("0" = brak); company ma ~94% braków -> tylko flaga
    df["agent"] = df["agent"].fillna(0).astype(int).astype(str)
    df = df.drop(columns=["company"])
    for c in CAT_COLS:
        df[c] = df[c].astype(object)
    return df
