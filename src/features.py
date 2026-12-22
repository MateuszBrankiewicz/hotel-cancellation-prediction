"""Pipeline'y przetwarzania danych (imputacja, kodowanie, skalowanie, selekcja cech, PCA)."""
from sklearn.compose import ColumnTransformer
from sklearn.decomposition import PCA
from sklearn.feature_selection import SelectKBest, f_classif
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import MinMaxScaler, OneHotEncoder, RobustScaler, StandardScaler

from src.config import CAT_COLS, NUM_COLS, RANDOM_STATE

SCALERS = {
    "none": lambda: "passthrough",
    "standard": StandardScaler,
    "minmax": MinMaxScaler,
    "robust": RobustScaler,
}


def build_preprocessor(scaler: str = "standard", num_cols=NUM_COLS, cat_cols=CAT_COLS) -> ColumnTransformer:
    num = Pipeline([
        ("impute", SimpleImputer(strategy="median")),
        ("scale", SCALERS[scaler]()),
    ])
    cat = Pipeline([
        ("impute", SimpleImputer(strategy="constant", fill_value="missing")),
        # rzadkie kategorie (np. kraje, agenci) łączone w jedną "infrequent"
        ("onehot", OneHotEncoder(handle_unknown="infrequent_if_exist", min_frequency=100,
                                 sparse_output=False)),
    ])
    return ColumnTransformer([("num", num, list(num_cols)), ("cat", cat, list(cat_cols))],
                             verbose_feature_names_out=False)


def make_pipeline(model, scaler: str = "standard", reducer: tuple | None = None) -> Pipeline:
    """Pełny pipeline: preprocessing -> (opcjonalnie selekcja / PCA) -> model.

    reducer: None | ("kbest", k) | ("pca", n_components)
    """
    steps = [("prep", build_preprocessor(scaler))]
    if reducer is not None:
        kind, param = reducer
        if kind == "kbest":
            steps.append(("reduce", SelectKBest(f_classif, k=param)))
        elif kind == "pca":
            steps.append(("reduce", PCA(n_components=param, random_state=RANDOM_STATE)))
        else:
            raise ValueError(kind)
    steps.append(("model", model))
    return Pipeline(steps)
