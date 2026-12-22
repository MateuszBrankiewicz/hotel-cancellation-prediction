# 🏨 Hotel Booking Cancellation Prediction

> Czy klient anuluje rezerwację? Klasyfikacja binarna na 87 tys. unikalnych rezerwacji hotelowych.

**Najlepszy model: Gradient Boosting · ROC AUC = 0.914 · F1 = 0.733 · recall = 0.79** (zbiór testowy, próg dobrany pod max F1)

![ROC i Precision-Recall](reports/figures/05_roc_pr_curves.png)

Projekt zaliczeniowy z przedmiotu **Systemy sztucznej inteligencji**. Obejmuje cały proces pracy z danymi:
EDA → czyszczenie i przygotowanie danych → porównanie 6 modeli z walidacją krzyżową → strojenie
hiperparametrów → sieć neuronowa MLP → analiza progu decyzyjnego, błędów i ograniczeń.

---

## 📌 Problem

Anulowane rezerwacje to realny koszt dla hoteli: puste pokoje, utracony przychód, ryzykowny overbooking.
Cel: na podstawie informacji **dostępnych w momencie rezerwacji** przewidzieć, czy zostanie ona anulowana.

- **Typ problemu:** klasyfikacja binarna, zmienna docelowa `is_canceled` (1 = anulowana)
- **Metryki:** accuracy, precision, recall, F1, ROC AUC, PR AUC (average precision)

## 📊 Dane

| | |
|---|---|
| Źródło | [Kaggle – Hotel Booking Demand](https://www.kaggle.com/datasets/jessemostipak/hotel-booking-demand) |
| Publikacja | Antonio, N., Almeida, A., Nunes, L. (2019). *Hotel booking demand datasets*. Data in Brief, 22, 41–49. [doi](https://doi.org/10.1016/j.dib.2018.11.126) |
| Obserwacje | 119 390 rezerwacji (przyjazdy 07.2015 – 08.2017), City Hotel (Lizbona) i Resort Hotel (Algarve) |
| Cechy | 31 + target: 19 liczbowych, 12 kategorycznych (w tym daty) |
| Klasy | 37% anulowanych (surowe) → 27.5% po usunięciu duplikatów |

### Kluczowe decyzje przy przygotowaniu danych

| Problem | Decyzja |
|---|---|
| **31 994 duplikatów (27%)** – brak ID rezerwacji, najpewniej rezerwacje grupowe | Usunięte. Z duplikatami CV ROC AUC = 0.944, bez = 0.906 → identyczne wiersze w foldzie uczącym i walidacyjnym **sztucznie zawyżają wynik** |
| **Data leakage:** `reservation_status` (Canceled / Check-Out / No-Show) jednoznacznie wyznacza target; `assigned_room_type` znany dopiero przy zameldowaniu | Kolumny usunięte |
| Braki: `company` 94%, `agent` 14%, `country` 0.4% | `company` → flaga `has_company`; `agent` → kategoria (0 = brak); `country` → "unknown" |
| Rekordy niemożliwe: 0 gości (166), `adr` < 0 lub = 5400 | Usunięte |
| Outliery `lead_time`, długie pobyty | Realne wartości – zostają (porównany RobustScaler) |
| 158 cech po One-Hot Encoding | Rzadkie kategorie (<100 wystąpień) łączone w „infrequent” |

## 📈 Wyniki

### Finalne modele – zbiór testowy (17 446 rezerwacji, próg 0.5)

| Model | Accuracy | Precision | Recall | F1 | ROC AUC | PR AUC | CV ROC AUC |
|---|---|---|---|---|---|---|---|
| Baseline (najczęstsza klasa) | 0.725 | – | 0.000 | 0.000 | 0.500 | 0.275 | 0.500 |
| Regresja logistyczna (strojona) | 0.766 | 0.550 | **0.810** | 0.655 | 0.859 | 0.681 | 0.853 |
| KNN (k=15) | 0.803 | 0.681 | 0.536 | 0.600 | 0.845 | 0.671 | 0.835 |
| Drzewo decyzyjne | 0.798 | 0.629 | 0.645 | 0.637 | 0.751 | 0.506 | 0.739 |
| Random Forest (strojony) | 0.846 | **0.758** | 0.648 | 0.699 | 0.912 | 0.798 | 0.908 |
| **Gradient Boosting (strojony)** | **0.848** | 0.750 | 0.669 | **0.707** | **0.914** | **0.801** | **0.910** |
| MLP (256, ReLU) | 0.837 | 0.739 | 0.629 | 0.679 | 0.904 | 0.783 | 0.898 |

![Porównanie](reports/figures/05_final_comparison.png)

### Strojenie hiperparametrów (5-fold CV, przed → po)

| Model | Metoda | ROC AUC | F1 | Recall |
|---|---|---|---|---|
| Regresja logistyczna | GridSearchCV (10 kombinacji) | 0.852 → 0.853 | 0.580 → **0.649** | 0.507 → **0.801** |
| Random Forest | RandomizedSearchCV (20 × 3-fold) | 0.902 → 0.908 | 0.689 → 0.691 | 0.629 → 0.635 |
| Gradient Boosting | RandomizedSearchCV (30 × 3-fold) | 0.904 → **0.910** | 0.685 → **0.702** | 0.635 → 0.663 |
| MLP | dobór parametrów krok po kroku | 0.887 → 0.898 | 0.672 → 0.682 | 0.660 → 0.639 |

Duży skok F1 regresji logistycznej to zasługa `class_weight="balanced"` – model przesuwa się w stronę wyższego
recall kosztem precyzji, ale jego zdolność rozróżniania klas (ROC AUC) prawie się nie zmienia.

![Strojenie](reports/figures/04_tuning_before_after.png)

### Sieć neuronowa (MLP)

Wejście: 147–158 cech (OHE + standaryzacja) → warstwy ukryte ReLU → 1 neuron sigmoidalny, Adam, entropia krzyżowa.

| Parametr | Badane wartości | Wybrane | Obserwacja |
|---|---|---|---|
| architektura | (16) … (256,128,64) | (256,) | różnice ≤ 0.004 ROC AUC – większa sieć nie pomaga, dane tabelaryczne |
| aktywacja | relu / tanh / logistic | relu | tanh i logistic gorsze i wolniejsze |
| alpha (L2) | 1e-5 … 1.0 | 1e-4 | alpha = 1 wyraźnie niedouczona (0.886) |
| learning rate | 1e-4 … 1e-2 | 1e-3 | za mały → 69 epok, za duży → niestabilnie |
| early stopping | tak / nie (150 epok) | tak | **bez ES: train ROC AUC 0.98 vs walidacja 0.88 → przeuczenie** |

![MLP](reports/figures/04_mlp_parameter_sweeps.png)

### Wpływ przetwarzania danych (5-fold CV, ROC AUC)

| Model | bez skalowania | Standard | MinMax | Robust | SelectKBest(30) | PCA(95%) |
|---|---|---|---|---|---|---|
| Regresja logistyczna | 0.851 | **0.852** | 0.847 | 0.851 | 0.837 | 0.829 |
| KNN | 0.677 | 0.835 | 0.802 | 0.829 | **0.856** | 0.832 |
| Random Forest | 0.902 | 0.902 | 0.902 | 0.902 | 0.878 | 0.878 |

- KNN bez skalowania jest bezużyteczny (dominuje `lead_time`), a selekcja cech **pomaga** mu (mniej wymiarów → lepsze odległości).
- Drzewa są niewrażliwe na skalowanie; selekcja cech i PCA szkodzą wszystkim pozostałym modelom – po OHE cechy niosą informację, której liniowe filtry nie wychwytują.

![Preprocessing](reports/figures/03_preprocessing_heatmap.png)

### Próg decyzyjny (Gradient Boosting)

Próg dobrany na predykcjach out-of-fold ze **zbioru uczącego**, sprawdzony na testowym:

| Próg | Precision | Recall | F1 | Koszt* |
|---|---|---|---|---|
| 0.50 (domyślny) | 0.750 | 0.669 | 0.707 | 0.244 |
| **0.36 (max F1)** | 0.682 | **0.792** | **0.733** | 0.216 |
| 0.33 (min kosztu) | 0.663 | 0.815 | 0.731 | 0.216 |

\* założenie: niewykryte anulowanie (FN) kosztuje 2× więcej niż fałszywy alarm (FP).
Obniżenie progu wykrywa o **12 p.p. więcej anulowań** przy niewielkim spadku precyzji.

![Próg](reports/figures/05_threshold_analysis.png)

### Najważniejsze cechy (permutation importance)

`country` > `market_segment` > `required_car_parking_spaces` > `agent` > `lead_time` > `total_of_special_requests`.
Rezerwacje z miejscem parkingowym praktycznie nigdy nie są anulowane, a każde specjalne życzenie obniża ryzyko.

## 💡 Wnioski

1. **Wybrany model: Gradient Boosting (HistGradientBoosting) po strojeniu** – najwyższe CV ROC AUC (0.910),
   potwierdzone na teście (0.914, F1 0.733 przy progu 0.36). Wybór na podstawie walidacji krzyżowej, nie testu.
   Random Forest jest praktycznie równy (różnica w granicach odchylenia CV), ale GB ma nieco lepszy
   recall, F1 i PR AUC.
2. **Zespoły drzew > MLP > modele liniowe / KNN.** Na danych tabelarycznych z wieloma kategoriami sieć
   neuronowa nie pobiła boostingu, mimo strojenia – zgodnie z obserwacjami w literaturze.
3. **Strojenie daje mało (+0.005 ROC AUC)** w porównaniu z decyzjami o danych: duplikaty (+0.04 fałszywego
   wzrostu), leakage (fałszywe ~100%) i dobór progu (+0.03 F1, +12 p.p. recall).

## ⚠️ Ograniczenia

- **Walidacja czasowa:** uczenie na 2015–16, test na 2017 → ROC AUC spada z **0.914 do 0.831**, recall do 0.49.
  Odsetek anulowań rośnie z roku na rok (20% → 27% → 32%) – model wymaga regularnego douczania.
- Dane z **dwóch hoteli w Portugalii** – wyniki nie przenoszą się automatycznie na inne obiekty.
- `country` (najważniejsza cecha) w oryginalnych danych mogła być uzupełniana przy zameldowaniu, co mogło
  częściowo wprowadzić leakage (kraj „PRT” jest nadreprezentowany wśród anulowań).
- `booking_changes`, `days_in_waiting_list` mogą zmieniać się w czasie – w produkcji trzeba by użyć ich stanu
  z chwili predykcji.
- Brak ID rezerwacji uniemożliwia odróżnienie prawdziwych duplikatów od identycznych rezerwacji grupowych.
- Koszt błędów (FN = 2 × FP) to założenie ilustracyjne – realne wartości zna hotel.

## 🗂️ Struktura repozytorium

```
├── main.py                       # uruchamia wszystkie etapy po kolei
├── scripts/
│   ├── 01_eda.py                 # opis danych, statystyki, braki, duplikaty, wizualizacje, korelacje, outliery, leakage
│   ├── 02_preprocessing.py       # czyszczenie, cechy, podział, pipeline, selekcja cech, PCA, eksperyment z duplikatami
│   ├── 03_models_cv.py           # baseline + 5 modeli, 5-fold CV, macierze pomyłek, wpływ przetwarzania danych
│   ├── 04_tuning_and_mlp.py      # GridSearch / RandomizedSearch, MLP i wpływ jej parametrów
│   └── 05_evaluation.py          # ROC, PR, próg decyzyjny, analiza błędów, ważność cech, walidacja czasowa
├── src/
│   ├── config.py                 # ścieżki, stałe, listy cech
│   ├── data.py                   # wczytywanie, czyszczenie, inżynieria cech, podział
│   ├── features.py               # ColumnTransformer + Pipeline (skalery, SelectKBest, PCA)
│   ├── evaluation.py             # metryki, CV, analiza progu
│   └── viz.py                    # styl wykresów
├── reports/
│   ├── figures/                  # wszystkie wykresy (PNG)
│   └── tables/                   # wszystkie wyniki (CSV / JSON)
├── data/raw/                     # hotel_bookings.csv (nie commitowany – patrz data/README.md)
└── models/                       # best_model.joblib + metadane (nie commitowane)
```

Skrypty mają komórki `# %%` – w VS Code / PyCharm można je uruchamiać fragmentami jak notatnik.

## 🚀 Uruchomienie

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
# pobierz dane wg data/README.md do data/raw/hotel_bookings.csv
python main.py          # wszystkie etapy (~45 min na 8-rdzeniowym CPU)
python main.py 1 2      # tylko wybrane etapy
```

Czas: 01 ≈ 10 s, 02 ≈ 1 min, 03 ≈ 10 min, 04 ≈ 20 min, 05 ≈ 5 min. GPU nie jest potrzebne.
Wszystkie losowe elementy mają `random_state=42` – wyniki są powtarzalne.

## 🛠️ Technologie

Python 3.12 · pandas · NumPy · scikit-learn · SciPy · matplotlib · seaborn
