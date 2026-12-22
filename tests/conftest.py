"""Syntetyczne dane o strukturze zbioru Hotel Booking Demand – testy nie wymagają pobierania danych."""
import numpy as np
import pandas as pd
import pytest

from hotel_cancellation.config import MONTHS


def make_raw(n: int = 400, seed: int = 0) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    lead = rng.integers(0, 400, n)
    deposit = rng.choice(["No Deposit", "Non Refund", "Refundable"], n, p=[0.8, 0.15, 0.05])
    canceled = ((lead > 150) | (deposit == "Non Refund") | (rng.random(n) < 0.1)).astype(int)
    df = pd.DataFrame({
        "hotel": rng.choice(["City Hotel", "Resort Hotel"], n),
        "is_canceled": canceled,
        "lead_time": lead,
        "arrival_date_year": rng.choice([2015, 2016, 2017], n),
        "arrival_date_month": rng.choice(MONTHS, n),
        "arrival_date_week_number": rng.integers(1, 53, n),
        "arrival_date_day_of_month": rng.integers(1, 29, n),
        "stays_in_weekend_nights": rng.integers(0, 3, n),
        "stays_in_week_nights": rng.integers(0, 6, n),
        "adults": rng.integers(1, 4, n),
        "children": rng.choice([0.0, 1.0, np.nan], n, p=[0.85, 0.1, 0.05]),
        "babies": rng.choice([0, 1], n, p=[0.95, 0.05]),
        "meal": rng.choice(["BB", "HB", "SC"], n),
        "country": rng.choice(["PRT", "GBR", "FRA", None], n),
        "market_segment": rng.choice(["Online TA", "Groups", "Direct"], n),
        "distribution_channel": rng.choice(["TA/TO", "Direct"], n),
        "is_repeated_guest": rng.choice([0, 1], n, p=[0.95, 0.05]),
        "previous_cancellations": rng.choice([0, 1], n, p=[0.9, 0.1]),
        "previous_bookings_not_canceled": rng.choice([0, 1], n, p=[0.9, 0.1]),
        "reserved_room_type": rng.choice(list("ABD"), n),
        "assigned_room_type": rng.choice(list("ABD"), n),
        "booking_changes": rng.integers(0, 3, n),
        "deposit_type": deposit,
        "agent": rng.choice([9.0, 240.0, np.nan], n),
        "company": rng.choice([np.nan, 40.0], n, p=[0.9, 0.1]),
        "days_in_waiting_list": rng.choice([0, 10], n, p=[0.95, 0.05]),
        "customer_type": rng.choice(["Transient", "Contract"], n),
        "adr": rng.normal(100, 30, n).clip(1),
        "required_car_parking_spaces": rng.choice([0, 1], n, p=[0.9, 0.1]),
        "total_of_special_requests": rng.integers(0, 3, n),
        "reservation_status": np.where(canceled == 1, "Canceled", "Check-Out"),
        "reservation_status_date": "2016-01-01",
    })
    return df


@pytest.fixture
def raw() -> pd.DataFrame:
    return make_raw()


@pytest.fixture
def xy(raw):
    from hotel_cancellation.data import DataCleaner, add_features, split_xy
    return split_xy(add_features(DataCleaner.clean(raw)[0]))
