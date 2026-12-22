"""Wczytywanie, czyszczenie i podział danych."""
import pandas as pd
from sklearn.model_selection import train_test_split

from src.config import (ADR_MAX, CAT_COLS, DATA_RAW, LEAKAGE_COLS, NUM_COLS,
                        RANDOM_STATE, TARGET, TEST_SIZE)


def load_raw() -> pd.DataFrame:
    """Wczytuje oryginalny CSV ("NULL" w kolumnach agent/company oznacza brak)."""
    return pd.read_csv(DATA_RAW, na_values=["NULL"])


def clean(df: pd.DataFrame, drop_duplicates: bool = True) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Wstępne czyszczenie. Zwraca (dane, log kolejnych kroków)."""
    log = [("dane surowe", len(df))]

    if drop_duplicates:
        df = df.drop_duplicates()
        log.append(("usunięcie duplikatów", len(df)))

    df = df.drop(columns=LEAKAGE_COLS)

    guests = df["adults"] + df["children"].fillna(0) + df["babies"]
    df = df[guests > 0]
    log.append(("usunięcie rezerwacji z 0 gości", len(df)))

    df = df[(df["adr"] >= 0) & (df["adr"] <= ADR_MAX)]
    log.append((f"usunięcie adr < 0 lub > {ADR_MAX}", len(df)))

    df = df.assign(
        children=df["children"].fillna(0).astype(int),
        country=df["country"].fillna("unknown"),
    )
    return df.reset_index(drop=True), pd.DataFrame(log, columns=["krok", "liczba_wierszy"])


def add_features(df: pd.DataFrame) -> pd.DataFrame:
    """Inżynieria cech."""
    df = df.copy()
    df["total_nights"] = df["stays_in_weekend_nights"] + df["stays_in_week_nights"]
    df["total_guests"] = df["adults"] + df["children"] + df["babies"]
    df["has_kids"] = ((df["children"] + df["babies"]) > 0).astype(int)
    df["has_agent"] = df["agent"].notna().astype(int)
    df["has_company"] = df["company"].notna().astype(int)
    # numer agenta traktujemy jako kategorię ("0" = brak agenta); company ma ~94% braków -> tylko flaga
    df["agent"] = df["agent"].fillna(0).astype(int).astype(str)
    df = df.drop(columns=["company"])
    for c in CAT_COLS:
        df[c] = df[c].astype(object)
    return df


def load_clean(drop_duplicates: bool = True) -> pd.DataFrame:
    """Dane po czyszczeniu i inżynierii cech (z kolumną arrival_date_year do podziału czasowego)."""
    df, _ = clean(load_raw(), drop_duplicates=drop_duplicates)
    return add_features(df)


def split_xy(df: pd.DataFrame):
    return df[NUM_COLS + CAT_COLS], df[TARGET]


def load_dataset(drop_duplicates: bool = True):
    """X_train, X_test, y_train, y_test – stratyfikowany podział losowy."""
    X, y = split_xy(load_clean(drop_duplicates))
    return train_test_split(X, y, test_size=TEST_SIZE, stratify=y, random_state=RANDOM_STATE)
