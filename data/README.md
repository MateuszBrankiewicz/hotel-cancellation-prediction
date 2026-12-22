# Dane

Zbiór **Hotel Booking Demand** (119 390 rezerwacji, 32 kolumny) – nie jest przechowywany w repozytorium.

| Katalog | Zawartość | Skąd |
|---|---|---|
| `raw/hotel_bookings.csv` | dane surowe | pobierane automatycznie przy pierwszym uruchomieniu |
| `processed/hotel_bookings_clean.csv` | dane po czyszczeniu i inżynierii cech (87 228 wierszy) | etap `prepare` |

Pobieranie ręczne: https://www.kaggle.com/datasets/jessemostipak/hotel-booking-demand → `hotel_bookings.csv`
do `data/raw/`. Automatycznie pobierana jest identyczna kopia z repozytorium
[TidyTuesday](https://github.com/rfordatascience/tidytuesday/tree/master/data/2020/2020-02-11).

## Źródło i licencja

Antonio, N., Almeida, A., Nunes, L. (2019). *Hotel booking demand datasets*. Data in Brief, 22, 41–49.
https://doi.org/10.1016/j.dib.2018.11.126 – licencja CC BY 4.0.
