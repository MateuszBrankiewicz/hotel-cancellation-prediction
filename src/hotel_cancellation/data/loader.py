"""Wczytywanie danych i podział na zbiory."""
from __future__ import annotations

import urllib.request

import pandas as pd
from sklearn.model_selection import train_test_split

from hotel_cancellation.config import (
    CAT_COLS,
    DATA_PROCESSED,
    DATA_RAW,
    DATA_URL,
    NUM_COLS,
    RANDOM_STATE,
    TARGET,
    TEST_SIZE,
)
from hotel_cancellation.data.cleaning import DataCleaner
from hotel_cancellation.data.features import add_features


def download_raw() -> None:
    """Pobiera surowe dane (kopia zbioru z Kaggle udostępniona w repozytorium TidyTuesday)."""
    DATA_RAW.parent.mkdir(parents=True, exist_ok=True)
    urllib.request.urlretrieve(DATA_URL, DATA_RAW)


def load_raw() -> pd.DataFrame:
    """Surowy CSV ("NULL" w kolumnach agent/company oznacza brak)."""
    if not DATA_RAW.exists():
        download_raw()
    return pd.read_csv(DATA_RAW, na_values=["NULL"])


def load_clean(drop_duplicates: bool = True) -> pd.DataFrame:
    """Dane po czyszczeniu i inżynierii cech (zawiera też arrival_date_year do walidacji czasowej)."""
    if drop_duplicates and DATA_PROCESSED.exists():
        df = pd.read_csv(DATA_PROCESSED, dtype={"agent": str}, keep_default_na=False,
                         na_values=[""])
        for c in CAT_COLS:
            df[c] = df[c].astype(object)
        return df
    df, _ = DataCleaner.clean(load_raw(), drop_duplicates=drop_duplicates)
    return add_features(df)


def split_xy(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.Series]:
    return df[NUM_COLS + CAT_COLS], df[TARGET]


def load_dataset(drop_duplicates: bool = True):
    """X_train, X_test, y_train, y_test – stratyfikowany podział 80/20."""
    X, y = split_xy(load_clean(drop_duplicates))
    return train_test_split(X, y, test_size=TEST_SIZE, stratify=y, random_state=RANDOM_STATE)
