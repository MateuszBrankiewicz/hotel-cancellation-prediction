"""Ścieżki, stałe i listy cech używane w całym projekcie."""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]

DATA_RAW = ROOT / "data" / "raw" / "hotel_bookings.csv"
DATA_PROCESSED = ROOT / "data" / "processed" / "hotel_bookings_clean.csv"
FIGURES = ROOT / "reports" / "figures"
TABLES = ROOT / "reports" / "tables"
MODELS = ROOT / "models"

DATA_URL = ("https://raw.githubusercontent.com/rfordatascience/tidytuesday/master/"
            "data/2020/2020-02-11/hotels.csv")

RANDOM_STATE = 42
TEST_SIZE = 0.2
VAL_SIZE = 0.2
CV_FOLDS = 5

TARGET = "is_canceled"

# Kolumny znane dopiero po fakcie -> zdradzają wynik (data leakage).
# assigned_room_type: pokój przydzielany jest przy zameldowaniu, czyli po ewentualnym anulowaniu.
LEAKAGE_COLS = ["reservation_status", "reservation_status_date", "assigned_room_type"]

# Pojedyncza wartość adr = 5400 to ewidentny błąd danych.
ADR_MAX = 1000

# SVM (jądro RBF) ma złożoność ~O(n²) – uczony na losowej, stratyfikowanej próbce zbioru uczącego.
SVM_MAX_SAMPLES = 20_000

MONTHS = ["January", "February", "March", "April", "May", "June", "July",
          "August", "September", "October", "November", "December"]

CAT_COLS = ["hotel", "arrival_date_month", "meal", "country", "market_segment",
            "distribution_channel", "reserved_room_type", "deposit_type",
            "customer_type", "agent"]

NUM_COLS = ["lead_time", "arrival_date_week_number", "arrival_date_day_of_month",
            "stays_in_weekend_nights", "stays_in_week_nights", "adults", "children",
            "babies", "is_repeated_guest", "previous_cancellations",
            "previous_bookings_not_canceled", "booking_changes", "days_in_waiting_list",
            "adr", "required_car_parking_spaces", "total_of_special_requests",
            # cechy wygenerowane
            "total_nights", "total_guests", "has_kids", "has_agent", "has_company"]

# Cechy ciągłe sprawdzane metodą IQR
OUTLIER_COLS = ["lead_time", "adr", "total_nights"]


def ensure_dirs() -> None:
    for d in (DATA_PROCESSED.parent, FIGURES, TABLES, MODELS):
        d.mkdir(parents=True, exist_ok=True)
