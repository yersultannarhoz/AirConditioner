"""The scikit-learn pipeline (outliers, missing values, encoding, scaling, model) and the models to compare.

Every step that learns something from the data (capping limits, medians, categories,
means and standard deviations) learns it in ``fit``, i.e. from the training set only,
and stores it inside the pipeline that is saved to ``models/model.joblib``.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import ColumnTransformer, TransformedTargetRegressor
from sklearn.dummy import DummyRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LinearRegression, RidgeCV
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from src import config

RIDGE_ALPHAS = np.logspace(-2, 3, 21)      # 0.01 ... 1000, chosen by internal cross-validation


class IQRCapper(BaseEstimator, TransformerMixin):
    """Cap numeric columns at ``Q1 - factor*IQR`` and ``Q3 + factor*IQR`` (lecture 13: "cap").

    The limits are computed in ``fit`` (training set) and reused in ``transform``
    (test set, new data). NaN values stay NaN; the imputer after this step fills them.
    """

    def __init__(self, factor: float = config.CAP_IQR_FACTOR):
        self.factor = factor

    def fit(self, X, y=None):
        values = pd.DataFrame(X).astype(float)
        q1, q3 = values.quantile(0.25), values.quantile(0.75)
        self.lower_ = (q1 - self.factor * (q3 - q1)).to_numpy()
        self.upper_ = (q3 + self.factor * (q3 - q1)).to_numpy()
        self.n_features_in_ = values.shape[1]
        return self

    def transform(self, X):
        return np.clip(pd.DataFrame(X).astype(float).to_numpy(), self.lower_, self.upper_)

    def get_feature_names_out(self, input_features=None):
        return np.asarray(input_features, dtype=object)


def build_preprocessor(min_brand_products: int = config.MIN_BRAND_PRODUCTS) -> ColumnTransformer:
    """Column-wise preprocessing; columns not listed in config are dropped.

    Brands with fewer than ``min_brand_products`` training products share one
    "infrequent" column; a brand never seen in training also goes there.
    """
    numeric = Pipeline([
        ("cap", IQRCapper()),
        # median: robust to the remaining skew; add_indicator keeps "was missing" as a feature
        ("impute", SimpleImputer(strategy="median", add_indicator=True)),
        ("scale", StandardScaler()),
    ])
    binary = Pipeline([
        ("impute", SimpleImputer(strategy="most_frequent")),
    ])
    brand = Pipeline([
        ("onehot", OneHotEncoder(handle_unknown="infrequent_if_exist",
                                 min_frequency=min_brand_products, sparse_output=False)),
    ])
    categorical = Pipeline([
        # a missing yes/no value is its own category, not the most frequent value
        ("impute", SimpleImputer(strategy="constant", fill_value="unknown")),
        ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
    ])
    other_categorical = [c for c in config.CATEGORICAL_FEATURES if c != "brand"]
    return ColumnTransformer([
        ("num", numeric, config.NUMERIC_FEATURES),
        ("bin", binary, config.BINARY_FEATURES),
        ("brand", brand, ["brand"]),
        ("cat", categorical, other_categorical),
    ])


def log_target(regressor) -> TransformedTargetRegressor:
    """Fit the regressor on ln(price); predictions are converted back to KZT with exp."""
    return TransformedTargetRegressor(regressor=regressor, func=np.log, inverse_func=np.exp)


def make_pipeline(regressor, min_brand_products: int = config.MIN_BRAND_PRODUCTS) -> Pipeline:
    return Pipeline([("prep", build_preprocessor(min_brand_products)), ("model", regressor)])


def candidate_models() -> dict[str, Pipeline]:
    """Models compared with cross-validation, from the baseline to the improvements."""
    return {
        "baseline_median": make_pipeline(DummyRegressor(strategy="median")),
        "linear": make_pipeline(LinearRegression()),
        "linear_log_target": make_pipeline(log_target(LinearRegression())),
        "ridge_log_target": make_pipeline(log_target(RidgeCV(alphas=RIDGE_ALPHAS))),
        # every brand gets its own column; Ridge shrinks the coefficients of brands with few products
        "ridge_log_all_brands": make_pipeline(log_target(RidgeCV(alphas=RIDGE_ALPHAS)), min_brand_products=1),
    }


def coefficients(pipeline: Pipeline) -> pd.DataFrame:
    """Coefficients of a fitted linear pipeline with feature names and, for numeric
    features, the standard deviation (in real units) that one unit of the coefficient means."""
    regressor = pipeline.named_steps["model"]
    log_scale = isinstance(regressor, TransformedTargetRegressor)
    linear = regressor.regressor_ if log_scale else regressor
    prep = pipeline.named_steps["prep"]
    names = prep.get_feature_names_out()
    table = pd.DataFrame({"feature": names, "coef": linear.coef_})
    scaler = prep.named_transformers_["num"].named_steps["scale"]
    scaled_names = prep.named_transformers_["num"].get_feature_names_out(config.NUMERIC_FEATURES)
    std = dict(zip("num__" + pd.Index(scaled_names), scaler.scale_))
    table["one_unit_means"] = table["feature"].map(lambda f: f"+1 SD = {std[f]:.3g}" if f in std else "0 -> 1")
    if log_scale:
        table["effect_pct"] = (np.exp(table["coef"]) - 1) * 100
    return table
