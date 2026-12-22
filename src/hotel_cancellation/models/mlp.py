"""Wielowarstwowy perceptron w PyTorch (laboratorium: sieci neuronowe).

SimpleMultiLayerPerceptron: Linear -> aktywacja -> (Dropout) -> ... -> Linear (logity, bez Softmax),
funkcja straty CrossEntropyLoss, optymalizator Adam.
TorchMLPClassifier opakowuje sieć w interfejs scikit-learn (fit / predict / predict_proba), dzięki czemu
działa w Pipeline, cross_validate i GridSearchCV tak samo jak modele klasyczne.
"""
from __future__ import annotations

import numpy as np
import torch
from sklearn.base import BaseEstimator, ClassifierMixin
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

ACTIVATIONS = {"relu": nn.ReLU, "sigmoid": nn.Sigmoid, "tanh": nn.Tanh}


def get_activation_function(activation_type: str) -> nn.Module:
    if activation_type not in ACTIVATIONS:
        raise ValueError(f"Nieznana funkcja aktywacji: {activation_type}")
    return ACTIVATIONS[activation_type]()


class SimpleMultiLayerPerceptron(nn.Module):
    def __init__(self, input_size: int, hidden_layers=(64, 32), activation_type: str = "relu",
                 num_classes: int = 2, dropout: float = 0.0):
        super().__init__()
        layers, prev = [], input_size
        for h in hidden_layers:
            layers += [nn.Linear(prev, h), get_activation_function(activation_type)]
            if dropout > 0:
                layers.append(nn.Dropout(dropout))
            prev = h
        layers.append(nn.Linear(prev, num_classes))  # logity – Softmax jest wewnątrz CrossEntropyLoss
        self.network = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.network(x)


class TorchMLPClassifier(ClassifierMixin, BaseEstimator):
    def __init__(self, hidden_layers=(64, 32), activation: str = "relu", dropout: float = 0.0,
                 learning_rate: float = 1e-3, epochs: int = 20, batch_size: int = 256,
                 random_state: int = 42, n_threads: int = 1):
        self.hidden_layers = hidden_layers
        self.activation = activation
        self.dropout = dropout
        self.learning_rate = learning_rate
        self.epochs = epochs
        self.batch_size = batch_size
        self.random_state = random_state
        self.n_threads = n_threads

    @staticmethod
    def _tensor(X) -> torch.Tensor:
        return torch.as_tensor(np.asarray(X, dtype=np.float32))

    def _loss(self, X: torch.Tensor, y: torch.Tensor) -> float:
        self.model_.eval()
        with torch.no_grad():
            return float(self.criterion_(self.model_(X), y))

    def fit(self, X, y, X_val=None, y_val=None):
        """Uczy sieć przez `epochs` epok. Opcjonalny zbiór walidacyjny służy tylko do zapisu krzywej uczenia."""
        torch.set_num_threads(self.n_threads)
        torch.manual_seed(self.random_state)
        self.classes_, y_idx = np.unique(np.asarray(y), return_inverse=True)
        X_t, y_t = self._tensor(X), torch.as_tensor(y_idx, dtype=torch.long)
        self.model_ = SimpleMultiLayerPerceptron(X_t.shape[1], tuple(self.hidden_layers), self.activation,
                                                 len(self.classes_), self.dropout)
        self.criterion_ = nn.CrossEntropyLoss()
        optimizer = torch.optim.Adam(self.model_.parameters(), lr=self.learning_rate)
        loader = DataLoader(TensorDataset(X_t, y_t), batch_size=self.batch_size, shuffle=True,
                            generator=torch.Generator().manual_seed(self.random_state))
        if X_val is not None:
            Xv = self._tensor(X_val)
            yv = torch.as_tensor(np.searchsorted(self.classes_, np.asarray(y_val)), dtype=torch.long)
        self.history_ = {"train_loss": [], "val_loss": []}
        for _ in range(self.epochs):
            self.model_.train()
            running, seen = 0.0, 0
            for xb, yb in loader:
                optimizer.zero_grad(set_to_none=True)
                loss = self.criterion_(self.model_(xb), yb)
                loss.backward()
                optimizer.step()
                running += loss.item() * yb.size(0)
                seen += yb.size(0)
            self.history_["train_loss"].append(running / seen)
            if X_val is not None:
                self.history_["val_loss"].append(self._loss(Xv, yv))
        return self

    def predict_proba(self, X) -> np.ndarray:
        torch.set_num_threads(self.n_threads)
        self.model_.eval()
        with torch.no_grad():
            return torch.softmax(self.model_(self._tensor(X)), dim=1).numpy()

    def predict(self, X) -> np.ndarray:
        return self.classes_[self.predict_proba(X).argmax(axis=1)]
