"""Selekcja cech metodami filtrującymi (laboratorium: dobór cech).

* korelacja – |r Pearsona| cechy ze zmienną docelową powyżej progu,
* informacja wzajemna (mutual_info_classif) – MI powyżej progu.
Selektory działają na cechach po zakodowaniu i są częścią Pipeline (dopasowanie tylko na danych uczących).
"""
from __future__ import annotations

import numpy as np
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.feature_selection import mutual_info_classif

from hotel_cancellation.config import RANDOM_STATE


class _ThresholdSelector(BaseEstimator, TransformerMixin):
    def _scores(self, X, y):  # pragma: no cover - abstrakcyjna
        raise NotImplementedError

    def fit(self, X, y):
        X = np.asarray(X, dtype=float)
        self.scores_ = np.nan_to_num(self._scores(X, np.asarray(y)))
        self.support_ = self.scores_ > self.threshold
        if not self.support_.any():  # zawsze zostaw przynajmniej najlepszą cechę
            self.support_[np.argmax(self.scores_)] = True
        self.n_features_in_ = X.shape[1]
        return self

    def transform(self, X):
        return np.asarray(X, dtype=float)[:, self.support_]

    def get_feature_names_out(self, input_features=None):
        return np.asarray(input_features, dtype=object)[self.support_]


class CorrelationSelector(_ThresholdSelector):
    def __init__(self, threshold: float = 0.05):
        self.threshold = threshold

    def _scores(self, X, y):
        Xc = X - X.mean(axis=0)
        yc = y - y.mean()
        denom = np.sqrt((Xc ** 2).sum(axis=0) * (yc ** 2).sum())
        with np.errstate(invalid="ignore", divide="ignore"):
            return np.abs(Xc.T @ yc / denom)


class MutualInfoSelector(_ThresholdSelector):
    def __init__(self, threshold: float = 0.005, max_samples: int = 20_000):
        self.threshold = threshold
        self.max_samples = max_samples

    def _scores(self, X, y):
        rng = np.random.default_rng(RANDOM_STATE)
        if len(X) > self.max_samples:
            idx = rng.choice(len(X), self.max_samples, replace=False)
            X, y = X[idx], y[idx]
        # kolumny zero-jedynkowe (One-Hot) traktowane jako dyskretne -> szybciej i dokładniej
        discrete = np.array([np.isin(np.unique(col), [0.0, 1.0]).all() for col in X.T])
        return mutual_info_classif(X, y, discrete_features=discrete, random_state=RANDOM_STATE)
