# 🏨 Hotel Booking Cancellation Prediction

[![tests](https://github.com/MateuszBrankiewicz/hotel-cancellation-prediction/actions/workflows/tests.yml/badge.svg)](https://github.com/MateuszBrankiewicz/hotel-cancellation-prediction/actions/workflows/tests.yml)
![Python](https://img.shields.io/badge/python-3.11%2B-blue)
![scikit-learn](https://img.shields.io/badge/scikit--learn-1.6%2B-orange)
![PyTorch](https://img.shields.io/badge/PyTorch-2.x-red)

> Czy klient anuluje rezerwację? Klasyfikacja binarna na 87 tys. unikalnych rezerwacji hotelowych.

**Najlepszy model: Random Forest · ROC AUC = 0.913 · F1 = 0.732 · recall = 0.84** (zbiór testowy, próg wyznaczony metodą minimalnej odległości od punktu idealnego na krzywej ROC)

![ROC i Precision-Recall](reports/figures/06_roc_pr_curves.png)

Projekt zaliczeniowy z przedmiotu **Systemy sztucznej inteligencji**. Wykorzystuje metody
poznane na zajęciach laboratoryjnych: przygotowanie danych (imputacja, skalowanie, kodowanie, IQR, PCA, selekcja
cech korelacją i informacją wzajemną), klasyfikatory Naive Bayes / KNN / SVM / drzewo decyzyjne /
Random Forest, walidację krzyżową, Grid i Randomized Search, metryki z krzywymi ROC i PR oraz wybór progu
(Youden, minimalna odległość), wykrywanie anomalii (Isolation Forest, LOF) i sieć MLP w PyTorch.
Spoza zajęć pochodzą tylko narzędzia pomocnicze: `Pipeline` / `ColumnTransformer` ze scikit-learn
(przetwarzanie dopasowywane wyłącznie na foldzie uczącym, bez wycieku danych w walidacji krzyżowej)
oraz `DummyClassifier` jako punkt odniesienia.

---

## 📌 Problem

Anulowane rezerwacje to realny koszt dla hoteli: puste pokoje, utracony przychód, ryzykowny overbooking.
Cel: na podstawie informacji **dostępnych w momencie rezerwacji** przewidzieć, czy zostanie ona anulowana.

- **Typ problemu:** klasyfikacja binarna, zmienna docelowa `is_canceled` (1 = anulowana)
- **Metryki:** accuracy, precision, recall, F1, macierz pomyłek, ROC AUC, PR AUC

## 📊 Dane

| | |
|---|---|
| Źródło | [Kaggle – Hotel Booking Demand](https://www.kaggle.com/datasets/jessemostipak/hotel-booking-demand) (CC BY 4.0) |
| Publikacja | Antonio, N., Almeida, A., Nunes, L. (2019). *Hotel booking demand datasets*. Data in Brief, 22, 41–49. [doi](https://doi.org/10.1016/j.dib.2018.11.126) |
| Obserwacje | 119 390 rezerwacji (przyjazdy 07.2015 – 08.2017), City Hotel (Lizbona) i Resort Hotel (Algarve) |
| Cechy | 31 + zmienna docelowa: 17 liczbowych, 14 kategorycznych (w tym daty i identyfikatory agentów) |
| Klasy | 37% anulowanych (dane surowe) → 27.5% po usunięciu duplikatów |

### Kluczowe decyzje przy przygotowaniu danych

| Problem | Decyzja |
|---|---|
| **31 994 duplikatów (27%)**: brak ID rezerwacji, najpewniej rezerwacje grupowe | Usunięte. Z duplikatami CV ROC AUC = 0.957, bez nich 0.904: te same wiersze w foldzie uczącym i walidacyjnym **sztucznie zawyżają wynik** |
| **Data leakage:** `reservation_status` (Canceled / Check-Out / No-Show) jednoznacznie wyznacza target; `assigned_room_type` znany dopiero przy zameldowaniu | Kolumny usunięte |
| Braki: `company` 94%, `agent` 14%, `country` 0.4% | `company` → flaga `has_company`; `agent` → kategoria (0 = brak); `country` → "unknown" |
| Rekordy niemożliwe: 0 gości (166), `adr` < 0 lub = 5400 | Usunięte |
| Obserwacje odstające (IQR) w `lead_time`, `adr`, długości pobytu | Realne wartości, więc zostają (usunięcie sprawdzone eksperymentalnie, nie pomaga) |
| 158 cech po One-Hot Encoding | Kategorie rzadsze niż 100 wystąpień łączone w „infrequent” |

## 📈 Wyniki

### Finalne modele: zbiór testowy (17 446 rezerwacji, domyślna reguła decyzyjna)

| Model | Accuracy | Precision | Recall | F1 | ROC AUC | PR AUC | CV ROC AUC |
|---|---|---|---|---|---|---|---|
| Baseline (najczęstsza klasa) | 0.725 | – | 0.000 | 0.000 | 0.500 | – | 0.500 |
| Naive Bayes | 0.616 | 0.406 | **0.849** | 0.549 | 0.773 | 0.559 | 0.770 |
| KNN | 0.814 | 0.707 | 0.552 | 0.620 | 0.857 | 0.698 | 0.848 |
| SVM (RBF, próbka 20 tys.) | 0.828 | 0.721 | 0.615 | 0.664 | 0.877 | 0.746 | 0.873 |
| Drzewo decyzyjne | 0.830 | 0.720 | 0.622 | 0.668 | 0.885 | 0.747 | 0.877 |
| **Random Forest** | **0.848** | **0.759** | 0.657 | **0.704** | **0.913** | **0.800** | **0.908** |
| MLP (PyTorch) | 0.837 | 0.721 | 0.666 | 0.692 | 0.903 | 0.779 | 0.899 |

Wszystkie modele po strojeniu hiperparametrów. Ostatnia kolumna to 5-krotna walidacja krzyżowa na zbiorze uczącym:
na jej podstawie wybierany jest najlepszy model, a zbiór testowy służy wyłącznie do końcowej oceny.

![Porównanie](reports/figures/06_final_comparison.png)

### Strojenie hiperparametrów (5-fold CV, przed → po)

| Model | Metoda | ROC AUC | F1 | Najlepsze parametry |
|---|---|---|---|---|
| Naive Bayes | GridSearchCV (12) | 0.748 → 0.770 | 0.533 → 0.550 | `var_smoothing=0.01` |
| KNN | RandomizedSearchCV (12) | 0.835 → 0.848 | 0.594 → 0.607 | `n_neighbors=29, weights=distance, p=1` |
| SVM | GridSearchCV (6) | 0.869 → 0.873 | 0.625 → 0.657 | `kernel=rbf, C=10` |
| Drzewo decyzyjne | GridSearchCV (90) | 0.739 → **0.877** | 0.620 → 0.657 | `max_depth=15, min_samples_leaf=20, entropy` |
| Random Forest | RandomizedSearchCV (20) | 0.902 → 0.908 | 0.689 → 0.698 | `300 drzew, max_features=0.2, min_samples_leaf=2` |
| MLP (PyTorch) | dobór krok po kroku | 0.890 → 0.899 | 0.660 → 0.686 | `[64, 32], ReLU, Adam lr=1e-3, batch 64, 11 epok` |

Największy zysk ma drzewo decyzyjne: bez ograniczenia głębokości jest silnie przeuczone (ROC AUC 0.74), a po
ograniczeniu `max_depth` i `min_samples_leaf` dorównuje SVM.

![Strojenie](reports/figures/04_tuning_before_after.png)

### Sieć neuronowa (MLP, PyTorch)

Architektura: 147–158 cech (One-Hot + standaryzacja) → `Linear → ReLU → … → Linear(2)` (logity),
`CrossEntropyLoss`, optymalizator Adam. Punkt wyjścia to konfiguracja z laboratorium (`[64, 32]`, ReLU,
lr = 1e-3, batch 256, 3 epoki).

| Parametr | Badane wartości | Wybrane | Obserwacja |
|---|---|---|---|
| liczba epok | 1–60 (krzywe uczenia) | 11 | **po 11 epokach strata walidacyjna rośnie, a ucząca dalej spada: przeuczenie** |
| architektura | (16) … (256, 128, 64) | (64, 32) | większe sieci lepiej dopasowują zbiór uczący (do 0.95), ale nie walidacyjny (≤ 0.897) |
| aktywacja | ReLU / tanh / sigmoid | ReLU | sigmoid wyraźnie gorsza (0.870): zanikający gradient |
| learning rate | 1e-4 … 1e-2 | 1e-3 | 1e-4 w 11 epokach się nie douczy (0.875) |
| dropout | 0 / 0.1 / 0.25 / 0.5 | 0 | przy wybranej liczbie epok regularyzacja nie jest potrzebna |
| batch size | 64 / 256 / 1024 | 64 | więcej kroków optymalizacji na epokę |

![MLP](reports/figures/05_mlp_parameter_sweeps.png)
![Krzywe uczenia](reports/figures/05_mlp_learning_curves.png)

### Wpływ przygotowania danych (5-fold CV, ROC AUC)

| Wariant | KNN | Naive Bayes | Random Forest |
|---|---|---|---|
| bez skalowania | 0.677 | 0.748 | **0.901** |
| StandardScaler | 0.835 | 0.748 | **0.901** |
| MinMaxScaler | 0.802 | 0.748 | **0.901** |
| RobustScaler | 0.829 | 0.748 | **0.901** |
| PowerTransformer (Yeo-Johnson) | 0.843 | 0.759 | 0.900 |
| log1p + StandardScaler | 0.846 | 0.758 | **0.901** |
| Label Encoding (zamiast One-Hot) | 0.822 | 0.733 | 0.899 |
| selekcja: korelacja \|r\| > 0.05 (38 cech) | 0.851 | 0.763 | 0.880 |
| selekcja: informacja wzajemna > 0.005 (24 cechy) | **0.853** | 0.766 | 0.875 |
| PCA (95% wariancji, 37 składowych) | 0.832 | **0.781** | 0.876 |
| usunięcie outlierów IQR (z foldu uczącego) | 0.828 | 0.754 | 0.898 |

- **KNN** bez skalowania jest prawie bezużyteczny, bo odległości zdominowane przez `lead_time` i `adr`.
  Najbardziej zyskuje na selekcji cech: mniej wymiarów to bardziej sensowne sąsiedztwo.
- **Naive Bayes** zyskuje na PCA: składowe główne są nieskorelowane, a to założenie modelu.
- **Random Forest** jest niewrażliwy na skalowanie, a selekcja cech i PCA mu szkodzą, bo tracą informację, którą drzewa potrafią wykorzystać.
- Usuwanie outlierów nie pomaga żadnemu modelowi: długie `lead_time` to realne, informatywne rezerwacje.

![Preprocessing](reports/figures/03_preprocessing_heatmap.png)

### Próg decyzyjny (Random Forest)

Progi wyznaczone na zbiorze walidacyjnym (20% zbioru uczącego), sprawdzone na zbiorze testowym:

| Próg | Accuracy | Precision | Recall | F1 |
|---|---|---|---|---|
| domyślny 0.50 | **0.848** | **0.759** | 0.657 | 0.704 |
| statystyka Youdena (J = TPR − FPR) 0.29 | 0.822 | 0.629 | **0.858** | 0.726 |
| **min. odległość od (0, 1) na ROC 0.31** | 0.831 | 0.650 | 0.839 | **0.732** |

Obniżenie progu wykrywa **o 18 p.p. więcej anulowań** kosztem precyzji. Dla hotelu przeoczone anulowanie
(pusty pokój) jest zwykle droższe niż fałszywy alarm, więc niższy próg ma sens biznesowy.

![Próg](reports/figures/06_threshold_analysis.png)

### Najważniejsze cechy (Random Forest)

`lead_time` > `country` > `agent` > `adr` > `total_of_special_requests` > daty przyjazdu > `market_segment`
> `required_car_parking_spaces`. Każde specjalne życzenie i zarezerwowane miejsce parkingowe obniża ryzyko anulowania.

### Analiza błędów

Model najsłabiej radzi sobie z rezerwacjami „last minute” (0–7 dni przed przyjazdem: recall 0.36) i z
segmentami Direct / Corporate (recall ~0.5), czyli tam, gdzie anulowania są rzadkie (9–15%). Najlepiej
z rezerwacjami grupowymi i z wyprzedzeniem ponad roku. Analiza wykrywania anomalii pokazuje, że rezerwacje
nietypowe wg Local Outlier Factor są anulowane w 56% (średnia 37%).

![Analiza błędów](reports/figures/06_error_analysis.png)

## 💡 Wnioski

1. **Wybrany model: Random Forest po strojeniu.** Ma najwyższe CV ROC AUC (0.908), co potwierdza zbiór
   testowy (0.913). Z progiem 0.31 osiąga F1 0.732 i wykrywa 84% anulowań.
2. **MLP jest drugi (0.899)** i wyprzedza SVM, drzewo, KNN i Naive Bayes, ale nie pokonuje lasu losowego.
   To typowe dla danych tabelarycznych z wieloma kategoriami. Sieć szybko się przeucza: optimum to 11 epok.
3. **Decyzje o danych ważą więcej niż strojenie.** Duplikaty dają fałszywe +0.05 ROC AUC, a wyciek przez
   `reservation_status` fałszywe ~100%. Dobór progu daje +0.03 F1 i +18 p.p. recall. Strojenie Random
   Forest dało tylko +0.006 ROC AUC, choć dla drzewa decyzyjnego było kluczowe (+0.14).

## ⚠️ Ograniczenia

- **Walidacja czasowa:** przy uczeniu na latach 2015–16 i teście na 2017 ROC AUC spada z **0.913 do 0.828**,
  a recall do 0.46. Odsetek anulowań rośnie z roku na rok (20% → 27% → 32%), więc model wymaga regularnego douczania.
- Dane pochodzą z **dwóch hoteli w Portugalii**, więc wyniki nie przenoszą się automatycznie na inne obiekty.
- `country` (druga najważniejsza cecha) mogła być w oryginalnym systemie uzupełniana przy zameldowaniu,
  co może oznaczać częściowy wyciek informacji.
- SVM z jądrem RBF uczony jest na próbce 20 tys. rezerwacji (złożoność ~O(n²)), co może zaniżać jego wynik.
- Brak ID rezerwacji uniemożliwia odróżnienie prawdziwych duplikatów od identycznych rezerwacji grupowych.
- PR AUC liczone jest jak na zajęciach (pole pod krzywą metodą trapezów). Dla modelu stałego daje to zawyżone
  0.64, dlatego w tabeli pominięto je dla baseline'u.

## 🗂️ Struktura repozytorium

```
├── src/hotel_cancellation/
│   ├── __main__.py               # CLI: python -m hotel_cancellation [etapy]
│   ├── config.py                 # ścieżki, stałe, listy cech
│   ├── data/
│   │   ├── loader.py             # wczytywanie, pobieranie, podział train/test
│   │   ├── cleaning.py           # DataCleaner: duplikaty, leakage, braki, IQR
│   │   └── features.py           # inżynieria cech
│   ├── preprocessing/
│   │   ├── transformer.py        # DataTransformer: imputacja, skalery, One-Hot / Label Encoding, PCA, Pipeline
│   │   └── selection.py          # selekcja cech: korelacja, informacja wzajemna
│   ├── models/
│   │   ├── factory.py            # ModelFactory: NB, KNN, SVM, drzewo, Random Forest, MLP
│   │   └── mlp.py                # SimpleMultiLayerPerceptron (PyTorch) + interfejs scikit-learn
│   ├── evaluation/
│   │   ├── metrics.py            # ClassificationMetrics
│   │   ├── thresholds.py         # ThresholdDetermination: Youden, min. odległość
│   │   └── validation.py         # walidacja krzyżowa
│   ├── visualization/style.py    # wspólny styl wykresów
│   └── experiments/              # etapy projektu (każdy ma funkcję run())
│       ├── eda.py                # 1. EDA
│       ├── preparation.py        # 2. przygotowanie danych
│       ├── model_comparison.py   # 3. porównanie modeli, CV, wpływ przetwarzania
│       ├── tuning.py             # 4. Grid / Randomized Search
│       ├── neural_network.py     # 5. MLP
│       └── evaluation.py         # 6. ROC, PR, próg, błędy, walidacja czasowa
├── tests/                        # testy jednostkowe (pytest, dane syntetyczne)
├── reports/
│   ├── figures/                  # 25 wykresów
│   └── tables/                   # 35 tabel z wynikami (CSV / JSON)
├── data/                         # dane surowe i przetworzone (nie w repozytorium; patrz data/README.md)
├── models/                       # zapisany najlepszy model (nie w repozytorium)
├── .github/workflows/tests.yml   # CI: lint + testy
├── Makefile
└── pyproject.toml
```

## 🚀 Uruchomienie

```bash
python -m venv .venv && source .venv/bin/activate
make install            # PyTorch (CPU) + pakiet; alternatywnie: pip install -e .
make all                # wszystkie etapy; dane pobiorą się automatycznie (~35 min na 8 rdzeniach)
```

Pojedyncze etapy: `make eda`, `make prepare`, `make models`, `make tuning`, `make mlp`, `make evaluate`
(lub `python -m hotel_cancellation eda prepare`). Etapy 4–6 korzystają z wyników poprzednich.

| Etap | Czas | Wynik |
|---|---|---|
| `eda` | ~10 s | statystyki, braki, wizualizacje, korelacje, outliery, anomalie, leakage |
| `prepare` | ~30 s | `data/processed/hotel_bookings_clean.csv`, selekcja cech, PCA, eksperyment z duplikatami |
| `models` | ~10 min | 5 modeli + baseline, CV, macierze pomyłek, 11 wariantów przetwarzania |
| `tuning` | ~20 min | Grid / Randomized Search dla 5 modeli |
| `mlp` | ~1.5 min | dobór parametrów sieci, krzywe uczenia, porównanie z modelami klasycznymi |
| `evaluate` | ~2.5 min | ROC, PR, progi, analiza błędów, ważność cech, walidacja czasowa, `models/best_model.joblib` |

Testy i lint: `make test`, `make lint`. Wszystkie losowe elementy mają `random_state=42`, więc wyniki są powtarzalne.

## 🛠️ Technologie

Python 3.11+ · pandas · NumPy · scikit-learn · PyTorch · matplotlib · seaborn · pytest · ruff · GitHub Actions
