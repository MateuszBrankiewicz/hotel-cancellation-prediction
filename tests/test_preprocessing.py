import numpy as np
import pytest

from hotel_cancellation.preprocessing import CorrelationSelector, DataTransformer, MutualInfoSelector


@pytest.mark.parametrize("scaler", list(DataTransformer.SCALERS))
@pytest.mark.parametrize("encoding", ["onehot", "label"])
def test_preprocessor_outputs_finite_matrix(xy, scaler, encoding):
    X, _ = xy
    Z = DataTransformer.build_preprocessor(scaler, encoding).fit_transform(X)
    assert Z.shape[0] == len(X)
    assert np.isfinite(Z).all()
    if encoding == "label":
        assert Z.shape[1] == X.shape[1]


def test_label_encoding_handles_unseen_category(xy):
    X, _ = xy
    prep = DataTransformer.build_preprocessor("none", "label").fit(X)
    X2 = X.head(3).copy()
    X2["country"] = "XYZ"
    assert np.isfinite(prep.transform(X2)).all()


def test_selectors_keep_informative_feature():
    rng = np.random.default_rng(0)
    y = rng.integers(0, 2, 500)
    X = np.column_stack([y + rng.normal(0, 0.1, 500), rng.normal(size=500), rng.normal(size=500)])
    for sel in (CorrelationSelector(0.3), MutualInfoSelector(0.1)):
        sel.fit(X, y)
        assert sel.support_[0] and not sel.support_[1:].any()
        assert sel.transform(X).shape == (500, 1)


def test_pipeline_with_selection_and_pca(xy):
    from sklearn.naive_bayes import GaussianNB
    X, y = xy
    pipe = DataTransformer.make_pipeline(GaussianNB(), selector=CorrelationSelector(0.0), pca=0.9).fit(X, y)
    assert pipe.predict(X).shape == (len(X),)
