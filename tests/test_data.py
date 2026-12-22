import pandas as pd

from hotel_cancellation.config import LEAKAGE_COLS
from hotel_cancellation.data import DataCleaner, add_features


def test_clean_removes_duplicates_leakage_and_invalid_rows(raw):
    dirty = pd.concat([raw, raw.head(10)], ignore_index=True)
    dirty.loc[0, "adr"] = -5
    dirty.loc[1, ["adults", "children", "babies"]] = 0
    df, log = DataCleaner.clean(dirty)
    assert not df.duplicated().any()
    assert not set(LEAKAGE_COLS) & set(df.columns)
    assert (df["adr"] >= 0).all()
    assert (df["adults"] + df["children"] + df["babies"] > 0).all()
    assert df[["children", "country"]].notna().all().all()
    assert log["liczba_wierszy"].iloc[-1] == len(df)


def test_iqr_outlier_mask_flags_extreme_values():
    df = pd.DataFrame({"x": [1, 2, 3, 4, 5, 1000]})
    assert DataCleaner.outlier_mask(df, ["x"]).tolist() == [False] * 5 + [True]
    assert len(DataCleaner.remove_outliers(df, ["x"])) == 5


def test_add_features(raw):
    df = add_features(DataCleaner.clean(raw)[0])
    assert (df["total_nights"] == df["stays_in_weekend_nights"] + df["stays_in_week_nights"]).all()
    assert set(df["has_agent"]) <= {0, 1}
    assert "company" not in df.columns
    assert df["agent"].map(type).eq(str).all()
