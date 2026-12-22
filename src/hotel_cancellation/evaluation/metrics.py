"""Metryki klasyfikacji (laboratorium: klasyfikatory i ich metryki)."""
from __future__ import annotations

import numpy as np
from sklearn.metrics import (
    accuracy_score,
    auc,
    confusion_matrix,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_curve,
)


class ClassificationMetrics:
    @staticmethod
    def accuracy(y_true, y_pred) -> float:
        return accuracy_score(y_true, y_pred)

    @staticmethod
    def precision(y_true, y_pred) -> float:
        return precision_score(y_true, y_pred, zero_division=0)

    @staticmethod
    def recall(y_true, y_pred) -> float:
        return recall_score(y_true, y_pred, zero_division=0)

    @staticmethod
    def f1_score(y_true, y_pred) -> float:
        return f1_score(y_true, y_pred, zero_division=0)

    @staticmethod
    def confusion_matrix(y_true, y_pred) -> np.ndarray:
        return confusion_matrix(y_true, y_pred)

    @staticmethod
    def roc_auc_score(y_true, y_score) -> float:
        fpr, tpr, _ = roc_curve(y_true, y_score)
        return auc(fpr, tpr)

    @staticmethod
    def pr_auc_score(y_true, y_score) -> float:
        precision, recall, _ = precision_recall_curve(y_true, y_score)
        return auc(recall, precision)

    @classmethod
    def summary(cls, y_true, y_pred, y_score=None) -> dict:
        out = {
            "accuracy": cls.accuracy(y_true, y_pred),
            "precision": cls.precision(y_true, y_pred),
            "recall": cls.recall(y_true, y_pred),
            "f1": cls.f1_score(y_true, y_pred),
        }
        if y_score is not None:
            out["roc_auc"] = cls.roc_auc_score(y_true, y_score)
            out["pr_auc"] = cls.pr_auc_score(y_true, y_score)
        return out
