"""Wybór progu decyzyjnego na podstawie krzywej ROC (laboratorium: klasyfikatory i ich metryki)."""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.metrics import roc_curve

from hotel_cancellation.evaluation.metrics import ClassificationMetrics


class ThresholdDetermination:
    @staticmethod
    def find_min_distance_threshold(y_true, y_score) -> float:
        """Próg, dla którego punkt krzywej ROC leży najbliżej punktu idealnego (FPR = 0, TPR = 1)."""
        fpr, tpr, thr = roc_curve(y_true, y_score)
        valid = np.isfinite(thr)
        dist = np.sqrt(fpr ** 2 + (1 - tpr) ** 2)
        return float(thr[valid][np.argmin(dist[valid])])

    @staticmethod
    def find_max_youden_threshold(y_true, y_score) -> float:
        """Próg maksymalizujący statystykę Youdena J = TPR − FPR."""
        fpr, tpr, thr = roc_curve(y_true, y_score)
        valid = np.isfinite(thr)
        return float(thr[valid][np.argmax((tpr - fpr)[valid])])

    @staticmethod
    def threshold_table(y_true, y_score, thresholds=None) -> pd.DataFrame:
        """Accuracy / precision / recall / F1 w funkcji progu."""
        if thresholds is None:
            thresholds = np.round(np.arange(0.05, 0.96, 0.01), 2)
        rows = [{"threshold": t, **ClassificationMetrics.summary(y_true, (y_score >= t).astype(int))}
                for t in thresholds]
        return pd.DataFrame(rows)
