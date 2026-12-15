"""Modelling pipeline (notebooks 04 to 06).

One common pre-processing is used for **all** the models, so that the comparison between
them is fair and the code is written once::

    DataCleaner -> FeatureBuilder -> (drop columns) -> impute / scale / one-hot -> model

Every step that learns something from the data (outlier caps, group medians, rare categories,
imputation values, scaling, one-hot categories) is a step of a scikit-learn ``Pipeline``.
When the pipeline is cross-validated, each step is re-fitted with the training part of each
fold only, so the validation fold never influences the pre-processing.
"""
import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import ColumnTransformer, make_column_selector
from sklearn.impute import SimpleImputer
from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score, roc_curve
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from src.cleaning import DataCleaner
from src.features import FeatureBuilder

RANDOM_STATE = 42
TARGET, ID = "TARGET", "SK_ID_CURR"


class ColumnDropper(BaseEstimator, TransformerMixin):
    """Drop the given columns (used for the decision on ``CODE_GENDER``, notebook 04)."""

    def __init__(self, columns=()):
        self.columns = columns

    def fit(self, X, y=None):
        return self

    def transform(self, X):
        return X.drop(columns=list(self.columns), errors="ignore")


def make_preprocessor():
    """Numeric: median imputation (+ "was missing" indicators) and scaling.
    Text: most frequent value imputation and one-hot encoding."""
    numeric = Pipeline([
        ("impute", SimpleImputer(strategy="median", add_indicator=True)),
        ("scale", StandardScaler()),
    ])
    categorical = Pipeline([
        ("impute", SimpleImputer(strategy="most_frequent")),
        ("onehot", OneHotEncoder(handle_unknown="ignore", min_frequency=0.005, sparse_output=False)),
    ])
    return ColumnTransformer([
        ("num", numeric, make_column_selector(dtype_include="number")),
        ("cat", categorical, make_column_selector(dtype_exclude="number")),
    ])


def build_preprocessing(drop_columns=()):
    """Cleaning + features + (optional column drop) + imputation / scaling / encoding."""
    return Pipeline([
        ("clean", DataCleaner()),
        ("features", FeatureBuilder()),
        ("drop", ColumnDropper(drop_columns)),
        ("prep", make_preprocessor()),
    ])


def build_pipeline(model, drop_columns=()):
    """Preprocessing + model in one Pipeline."""
    pre = build_preprocessing(drop_columns)
    return Pipeline(pre.steps + [("model", model)])


def feature_names(pipe):
    """Names of the columns that reach the model (after one-hot and indicators)."""
    return list(pipe.named_steps["prep"].get_feature_names_out())


def split_xy(df):
    return df.drop(columns=[TARGET]), df[TARGET].to_numpy()


# ---------------------------------------------------------------------------------------------
# metrics
# ---------------------------------------------------------------------------------------------
def ks_statistic(y, p):
    fpr, tpr, _ = roc_curve(y, p)
    return float(np.max(tpr - fpr))


def score_all(y, p):
    return {"roc_auc": roc_auc_score(y, p), "pr_auc": average_precision_score(y, p),
            "ks": ks_statistic(y, p), "brier": brier_score_loss(y, p)}
