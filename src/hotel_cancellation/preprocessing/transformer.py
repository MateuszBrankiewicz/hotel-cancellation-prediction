"""Transformacje danych: imputacja, kodowanie kategorii, skalowanie, PCA (laboratorium: przygotowanie danych).

Wszystkie kroki są składane w sklearnowy Pipeline, dzięki czemu w walidacji krzyżowej
są dopasowywane wyłącznie na foldzie uczącym (brak wycieku informacji ze zbioru walidacyjnego).
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import ColumnTransformer
from sklearn.decomposition import PCA
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import (
    FunctionTransformer,
    LabelEncoder,
    MinMaxScaler,
    OneHotEncoder,
    PowerTransformer,
    RobustScaler,
    StandardScaler,
)

from hotel_cancellation.config import CAT_COLS, NUM_COLS, RANDOM_STATE


class LabelEncodingTransformer(BaseEstimator, TransformerMixin):
    """LabelEncoder zastosowany osobno do każdej kolumny; kategorie niewidziane przy uczeniu -> -1."""

    def fit(self, X, y=None):
        X = pd.DataFrame(X)
        self.encoders_ = [LabelEncoder().fit(X[c].astype(str)) for c in X.columns]
        self.n_features_in_ = X.shape[1]
        return self

    def transform(self, X):
        X = pd.DataFrame(X)
        out = np.empty(X.shape, dtype=float)
        for j, (c, enc) in enumerate(zip(X.columns, self.encoders_)):
            mapping = {k: i for i, k in enumerate(enc.classes_)}
            out[:, j] = X[c].astype(str).map(mapping).fillna(-1).to_numpy()
        return out

    def get_feature_names_out(self, input_features=None):
        return np.asarray(input_features, dtype=object)


class DataTransformer:
    """Fabryka kroków przetwarzania danych."""

    SCALERS = {
        "none": lambda: "passthrough",
        "standard": StandardScaler,
        "minmax": MinMaxScaler,
        "robust": RobustScaler,
        "power": lambda: PowerTransformer(method="yeo-johnson"),
        "log": lambda: Pipeline([("log1p", FunctionTransformer(np.log1p, feature_names_out="one-to-one")),
                                 ("standard", StandardScaler())]),
    }

    @classmethod
    def scaler(cls, name: str):
        if name not in cls.SCALERS:
            raise ValueError(f"Nieznany skaler: {name}. Dostępne: {list(cls.SCALERS)}")
        return cls.SCALERS[name]()

    @classmethod
    def build_preprocessor(cls, scaler: str = "standard", encoding: str = "onehot",
                           num_cols=NUM_COLS, cat_cols=CAT_COLS) -> ColumnTransformer:
        """Cechy liczbowe: imputacja medianą + skalowanie.
        Cechy kategoryczne: imputacja najczęstszą wartością + One-Hot lub Label Encoding."""
        num = Pipeline([("impute", SimpleImputer(strategy="median")), ("scale", cls.scaler(scaler))])
        if encoding == "onehot":
            # kategorie rzadsze niż 100 wystąpień (np. kraje, agenci) łączone w jedną "infrequent"
            enc = OneHotEncoder(handle_unknown="infrequent_if_exist", min_frequency=100,
                                sparse_output=False)
            cat = Pipeline([("impute", SimpleImputer(strategy="most_frequent")), ("encode", enc)])
        elif encoding == "label":
            cat = Pipeline([("impute", SimpleImputer(strategy="most_frequent")),
                            ("encode", LabelEncodingTransformer()), ("scale", cls.scaler(scaler))])
        else:
            raise ValueError(f"Nieznane kodowanie: {encoding}")
        return ColumnTransformer([("num", num, list(num_cols)), ("cat", cat, list(cat_cols))],
                                 verbose_feature_names_out=False)

    @staticmethod
    def pca(n_components: float | int = 0.95) -> PCA:
        return PCA(n_components=n_components, random_state=RANDOM_STATE)

    @classmethod
    def make_pipeline(cls, model, scaler: str = "standard", encoding: str = "onehot",
                      selector=None, pca: float | int | None = None) -> Pipeline:
        """Preprocessing -> (opcjonalnie selekcja cech) -> (opcjonalnie PCA) -> model."""
        steps = [("prep", cls.build_preprocessor(scaler, encoding))]
        if selector is not None:
            steps.append(("select", selector))
        if pca is not None:
            steps.append(("pca", cls.pca(pca)))
        steps.append(("model", model))
        return Pipeline(steps)
