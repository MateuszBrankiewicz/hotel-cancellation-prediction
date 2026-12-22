import numpy as np
import pytest
from sklearn.model_selection import cross_validate

from hotel_cancellation.models import ModelFactory, TorchMLPClassifier
from hotel_cancellation.models.factory import positive_scores
from hotel_cancellation.preprocessing import DataTransformer

FAST = {"svm": {"max_samples": 150}, "random_forest": {"n_estimators": 20}, "mlp": {"epochs": 3}}


@pytest.mark.parametrize("name", list(ModelFactory.NAMES))
def test_every_model_fits_and_scores(xy, name):
    X, y = xy
    pipe = DataTransformer.make_pipeline(ModelFactory.create_model(name, FAST.get(name)))
    pipe.fit(X, y)
    assert set(np.unique(pipe.predict(X))) <= {0, 1}
    assert positive_scores(pipe, X).shape == (len(X),)


def test_unknown_model_raises():
    with pytest.raises(ValueError):
        ModelFactory.create_model("xgboost")


@pytest.mark.parametrize("name", ["svm", "mlp"])
def test_wrappers_are_recognised_as_classifiers(name):
    from sklearn.base import is_classifier
    assert is_classifier(ModelFactory.create_model(name))


def test_svm_is_trained_on_subsample(xy):
    X, y = xy
    pipe = DataTransformer.make_pipeline(ModelFactory.create_model("svm", {"max_samples": 100})).fit(X, y)
    assert pipe.named_steps["model"].estimator_.shape_fit_[0] == 100


def test_mlp_probabilities_and_history():
    rng = np.random.default_rng(0)
    X = rng.normal(size=(300, 5)).astype(np.float32)
    y = (X[:, 0] > 0).astype(int)
    clf = TorchMLPClassifier(hidden_layers=(8,), epochs=15, learning_rate=1e-2).fit(X, y, X_val=X, y_val=y)
    proba = clf.predict_proba(X)
    assert np.allclose(proba.sum(axis=1), 1, atol=1e-5)
    assert len(clf.history_["train_loss"]) == len(clf.history_["val_loss"]) == 15
    assert clf.history_["train_loss"][-1] < clf.history_["train_loss"][0]
    assert (clf.predict(X) == y).mean() > 0.9


def test_mlp_works_with_sklearn_cross_validation(xy):
    X, y = xy
    pipe = DataTransformer.make_pipeline(TorchMLPClassifier(epochs=2))
    res = cross_validate(pipe, X, y, cv=3, scoring="roc_auc", error_score="raise")
    assert np.isfinite(res["test_score"]).all()
