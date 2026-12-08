"""Preprocessing pipelines (Task 2, Ronak Soni).

Every option is an UNFITTED scikit-learn Pipeline. Put it in front of a model:

    from sklearn.pipeline import Pipeline
    from src.preprocessing import build_preprocessor

    model = Pipeline([
        ("prep", build_preprocessor("power")),
        ("clf", LogisticRegression(max_iter=5000)),
    ])

Inside cross-validation the whole pipeline is re-fitted on each set of training folds,
so scalers, power transforms, feature filters and PCA never see the validation fold
or the test set (no leakage).

Options (see VARIANTS):
    none          no change (for tree models, which do not need scaling)
    standard      StandardScaler
    log_standard  log1p, then StandardScaler
    power         Yeo-Johnson PowerTransformer (removes skew and standardises)
    robust        RobustScaler (median / IQR, less affected by outliers)
    drop_weak     remove the 4 weak features found in the EDA, then the base scaler
    corr_filter   remove one feature from each pair with |r| > 0.95, then the base scaler
    l1_select     base scaler, then keep only features with a non-zero L1-logistic weight
    ratios        add 10 "worst / mean" ratio features, then the base scaler
    pca           base scaler, then PCA keeping 95% of the variance
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.decomposition import PCA
from sklearn.feature_selection import SelectFromModel
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, PowerTransformer, RobustScaler, StandardScaler

from src import config as C

# Features with almost no signal on their own (EDA section 8: univariate ROC-AUC 0.44-0.51)
WEAK_FEATURES = ["texture_se", "fractal_dimension_mean", "smoothness_se", "symmetry_se"]

SCALERS = ["none", "standard", "log_standard", "power", "robust"]
COMPOSITES = ["drop_weak", "corr_filter", "l1_select", "ratios", "pca"]
VARIANTS = SCALERS + COMPOSITES


# ---------------------------------------------------------------- custom transformers
def _as_frame(X, columns=None) -> pd.DataFrame:
    """Turn the input into a DataFrame with column names (needed to select columns by name)."""
    if isinstance(X, pd.DataFrame):
        return X
    X = np.asarray(X)
    if columns is not None and len(columns) == X.shape[1]:
        cols = list(columns)
    elif X.shape[1] == len(C.FEATURES):          # plain array of the 30 features, in standard order
        cols = list(C.FEATURES)
    else:
        cols = [f"x{i}" for i in range(X.shape[1])]
    return pd.DataFrame(X, columns=cols)


class DropColumns(BaseEstimator, TransformerMixin):
    """Remove a fixed list of columns (by name)."""

    def __init__(self, columns=None):
        self.columns = columns

    def fit(self, X, y=None):
        X = _as_frame(X)
        self.feature_names_in_ = np.array(X.columns)
        self.n_features_in_ = X.shape[1]
        drop = set(self.columns or [])
        self.keep_ = [c for c in X.columns if c not in drop]
        return self

    def transform(self, X):
        return _as_frame(X, list(self.feature_names_in_))[self.keep_]

    def get_feature_names_out(self, input_features=None):
        return np.array(self.keep_)


class CorrelationFilter(BaseEstimator, TransformerMixin):
    """Remove redundant features: from every pair with |r| > threshold, keep only one.

    Features are visited from most to least correlated with the target (when y is given),
    and a feature is kept only if it is not highly correlated with any feature already kept.
    So from {radius, perimeter, area} the one most related to the diagnosis survives.
    Learned in fit(), i.e. from the training folds only.
    """

    def __init__(self, threshold: float = 0.95):
        self.threshold = threshold

    def fit(self, X, y=None):
        X = _as_frame(X)
        self.feature_names_in_ = np.array(X.columns)
        self.n_features_in_ = X.shape[1]
        corr = X.corr().abs()
        if y is not None:
            relevance = X.apply(lambda col: abs(np.corrcoef(col, np.asarray(y))[0, 1]))
            order = relevance.sort_values(ascending=False).index
        else:
            order = X.columns
        keep: list[str] = []
        for feat in order:
            if all(corr.loc[feat, k] <= self.threshold for k in keep):
                keep.append(feat)
        self.keep_ = [c for c in X.columns if c in keep]          # original column order
        self.dropped_ = [c for c in X.columns if c not in keep]
        return self

    def transform(self, X):
        return _as_frame(X, list(self.feature_names_in_))[self.keep_]

    def get_feature_names_out(self, input_features=None):
        return np.array(self.keep_)


class WorstMeanRatios(BaseEstimator, TransformerMixin):
    """Feature engineering: add `<name>_ratio = <name>_worst / <name>_mean` for the 10 measurements.

    It measures how much the most abnormal nuclei differ from the average nucleus in the same
    sample (a "variability" signal). Nothing is learned, so there is no leakage risk.
    """

    eps = 1e-6

    def fit(self, X, y=None):
        X = _as_frame(X)
        self.feature_names_in_ = np.array(X.columns)
        self.n_features_in_ = X.shape[1]
        return self

    def transform(self, X):
        X = _as_frame(X, list(self.feature_names_in_)).copy()
        for f in C.BASE_FEATURES:
            X[f"{f}_ratio"] = X[f"{f}_worst"] / (X[f"{f}_mean"] + self.eps)
        return X

    def get_feature_names_out(self, input_features=None):
        return np.array(list(self.feature_names_in_) + [f"{f}_ratio" for f in C.BASE_FEATURES])


# ---------------------------------------------------------------- builders
def _scaler_steps(name: str) -> list[tuple]:
    if name == "none":
        return [("identity", FunctionTransformer(feature_names_out="one-to-one"))]
    if name == "standard":
        return [("scale", StandardScaler())]
    if name == "log_standard":
        return [("log1p", FunctionTransformer(np.log1p, feature_names_out="one-to-one")),
                ("scale", StandardScaler())]
    if name == "power":
        return [("power", PowerTransformer(method="yeo-johnson", standardize=True))]
    if name == "robust":
        return [("scale", RobustScaler())]
    raise ValueError(f"unknown scaler {name!r}; choose from {SCALERS}")


def build_preprocessor(variant: str = "power", base: str = "power") -> Pipeline:
    """Return an unfitted preprocessing Pipeline.

    variant: one of VARIANTS.
    base:    the scaler used inside the composite variants (drop_weak, corr_filter,
             l1_select, ratios, pca). Ignored when variant is itself a scaler.
    """
    if variant in SCALERS:
        steps = _scaler_steps(variant)
    elif variant == "drop_weak":
        steps = [("drop_weak", DropColumns(WEAK_FEATURES))] + _scaler_steps(base)
    elif variant == "corr_filter":
        steps = [("corr_filter", CorrelationFilter(threshold=0.95))] + _scaler_steps(base)
    elif variant == "l1_select":
        l1 = LogisticRegression(l1_ratio=1, solver="liblinear", C=0.5, max_iter=5000,
                                random_state=C.RANDOM_STATE)
        steps = _scaler_steps(base) + [("l1_select", SelectFromModel(l1))]
    elif variant == "ratios":
        steps = [("ratios", WorstMeanRatios())] + _scaler_steps(base)
    elif variant == "pca":
        steps = _scaler_steps(base) + [("pca", PCA(n_components=0.95, random_state=C.RANDOM_STATE))]
    else:
        raise ValueError(f"unknown variant {variant!r}; choose from {VARIANTS}")
    return Pipeline(steps)


if __name__ == "__main__":
    # Quick self-test: python -m src.preprocessing
    from src.data import load_train

    X, y = load_train()
    print(f"{'variant':<14}{'output shape':>14}")
    for v in VARIANTS:
        out = build_preprocessor(v).fit_transform(X, y)
        print(f"{v:<14}{str(out.shape):>14}")
