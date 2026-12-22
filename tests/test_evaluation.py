import numpy as np
from sklearn.metrics import average_precision_score, roc_auc_score

from hotel_cancellation.evaluation import ClassificationMetrics, ThresholdDetermination


def test_metrics_match_sklearn():
    rng = np.random.default_rng(0)
    y = rng.integers(0, 2, 1000)
    s = y * 0.5 + rng.random(1000)
    assert np.isclose(ClassificationMetrics.roc_auc_score(y, s), roc_auc_score(y, s))
    assert abs(ClassificationMetrics.pr_auc_score(y, s) - average_precision_score(y, s)) < 0.02
    summary = ClassificationMetrics.summary(y, (s > 0.75).astype(int), s)
    assert set(summary) == {"accuracy", "precision", "recall", "f1", "roc_auc", "pr_auc"}


def test_thresholds_separate_perfectly_separable_scores():
    y = np.array([0, 0, 0, 1, 1, 1])
    s = np.array([0.1, 0.2, 0.3, 0.7, 0.8, 0.9])
    for t in (ThresholdDetermination.find_max_youden_threshold(y, s),
              ThresholdDetermination.find_min_distance_threshold(y, s)):
        assert ((s >= t).astype(int) == y).all()


def test_threshold_table_monotonic_recall():
    rng = np.random.default_rng(1)
    y = rng.integers(0, 2, 500)
    s = np.clip(y * 0.3 + rng.random(500) * 0.7, 0, 1)
    table = ThresholdDetermination.threshold_table(y, s)
    assert table["recall"].is_monotonic_decreasing
