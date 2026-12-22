"""Fabryka modeli klasyfikacyjnych (laboratoria: podstawowe mechanizmy ML, drzewa, klasyfikatory)."""
from __future__ import annotations

import numpy as np
from sklearn.base import BaseEstimator, ClassifierMixin, clone
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import GaussianNB
from sklearn.neighbors import KNeighborsClassifier
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier
from sklearn.utils.metaestimators import available_if

from hotel_cancellation.config import RANDOM_STATE, SVM_MAX_SAMPLES
from hotel_cancellation.models.mlp import TorchMLPClassifier


class SubsampledClassifier(ClassifierMixin, BaseEstimator):
    """Uczy model na losowej, stratyfikowanej próbce (dla metod o złożoności ~O(n²), np. SVM)."""

    def __init__(self, estimator, max_samples: int = SVM_MAX_SAMPLES, random_state: int = RANDOM_STATE):
        self.estimator = estimator
        self.max_samples = max_samples
        self.random_state = random_state

    def fit(self, X, y):
        if len(y) > self.max_samples:
            X, _, y, _ = train_test_split(X, y, train_size=self.max_samples, stratify=y,
                                          random_state=self.random_state)
        self.estimator_ = clone(self.estimator).fit(X, y)
        self.classes_ = self.estimator_.classes_
        return self

    def predict(self, X):
        return self.estimator_.predict(X)

    @available_if(lambda self: hasattr(self.estimator, "decision_function"))
    def decision_function(self, X):
        return self.estimator_.decision_function(X)

    @available_if(lambda self: hasattr(self.estimator, "predict_proba")
                  and getattr(self.estimator, "probability", True))
    def predict_proba(self, X):
        return self.estimator_.predict_proba(X)


class ModelFactory:
    """Tworzy model na podstawie nazwy i słownika parametrów."""

    NAMES = {
        "naive_bayes": "Naive Bayes",
        "knn": "KNN",
        "svm": "SVM",
        "decision_tree": "Drzewo decyzyjne",
        "random_forest": "Random Forest",
        "mlp": "MLP (PyTorch)",
    }

    @staticmethod
    def create_model(name: str, params: dict | None = None):
        p = dict(params or {})
        if name == "naive_bayes":
            return GaussianNB(**p)
        if name == "knn":
            return KNeighborsClassifier(**{"n_neighbors": 15, **p})
        if name == "svm":
            max_samples = p.pop("max_samples", SVM_MAX_SAMPLES)
            svc = SVC(**{"kernel": "rbf", "cache_size": 1000, "random_state": RANDOM_STATE, **p})
            return SubsampledClassifier(svc, max_samples=max_samples)
        if name == "decision_tree":
            return DecisionTreeClassifier(**{"random_state": RANDOM_STATE, **p})
        if name == "random_forest":
            return RandomForestClassifier(**{"n_estimators": 200, "random_state": RANDOM_STATE, **p})
        if name == "mlp":
            return TorchMLPClassifier(**p)
        raise ValueError(f"Nieznany model: {name}. Dostępne: {list(ModelFactory.NAMES)}")

    @classmethod
    def display_name(cls, name: str) -> str:
        return cls.NAMES.get(name, name)


def positive_scores(model, X) -> np.ndarray:
    """Wynik dla klasy pozytywnej: prawdopodobieństwo (predict_proba) lub odległość od hiperpłaszczyzny (SVM)."""
    if hasattr(model, "predict_proba"):
        return model.predict_proba(X)[:, 1]
    return model.decision_function(X)
