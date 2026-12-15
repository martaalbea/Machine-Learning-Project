"""Cleaning of the Home Credit ``application_train`` table.

Everything that is *learned from data* (the outlier caps) is learned **only from the
training set** with :func:`fit_caps` and then applied unchanged to any other set with
:func:`clean_data`. Everything else is a fixed rule that does not depend on the data, so it
cannot leak information from the test set.

Typical use::

    from src.cleaning import fit_caps, clean_data

    caps = fit_caps(train)              # learned on train only
    train_clean = clean_data(train, caps)
    test_clean = clean_data(test, caps)  # the same caps, never re-fitted

or, inside a scikit-learn ``Pipeline`` (re-fitted inside every CV fold)::

    Pipeline([("clean", DataCleaner()), ...])

The reasoning behind every rule is in notebooks 01 and 02.
"""
import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin

# DAYS_EMPLOYED placeholder: 365243 days (~1,000 years). Notebook 01, section 11.
DAYS_EMPLOYED_PLACEHOLDER = 365243

# Variables whose largest value in TRAIN is at least 3 times the second largest, i.e. with an isolated
# extreme value (notebook 02, section 13.1).
CAP_COLUMNS = [
    "AMT_INCOME_TOTAL",
    "OBS_30_CNT_SOCIAL_CIRCLE",
    "OBS_60_CNT_SOCIAL_CIRCLE",
    "DEF_30_CNT_SOCIAL_CIRCLE",
    "DEF_60_CNT_SOCIAL_CIRCLE",
]
# 99.99th percentile: only about 1 row in 10,000 is touched (notebook 02, section 13.2).
CAP_QUANTILE = 0.9999

HOUSING_SUFFIXES = ("_AVG", "_MODE", "_MEDI")


def fit_caps(train, columns=CAP_COLUMNS, quantile=CAP_QUANTILE):
    """Learn the upper cap of each column as a percentile of the TRAIN set.

    ``interpolation="higher"`` returns a value that really exists in the data, so a cap on a
    count variable is still an integer.
    """
    return {
        col: float(train[col].dropna().quantile(quantile, interpolation="higher"))
        for col in columns
        if col in train.columns
    }


def clean_data(df, caps):
    """Apply every cleaning rule to ``df`` and return a new DataFrame.

    Parameters
    ----------
    df : DataFrame with the original columns of ``application_train``.
    caps : dict ``{column: upper cap}`` learned on the training set with :func:`fit_caps`.
        Use ``{}`` to skip the capping step.
    """
    df = df.copy()

    # 1. DAYS_EMPLOYED = 365243 is a placeholder -> NaN + indicator column
    df["DAYS_EMPLOYED_ANOM"] = (df["DAYS_EMPLOYED"] == DAYS_EMPLOYED_PLACEHOLDER).astype(int)
    df["DAYS_EMPLOYED"] = df["DAYS_EMPLOYED"].replace(DAYS_EMPLOYED_PLACEHOLDER, np.nan)

    # 2. XNA / Unknown mean "not available"
    df = df.replace({"XNA": np.nan, "Unknown": np.nan})
    df["ORGANIZATION_TYPE"] = df["ORGANIZATION_TYPE"].fillna("Not applicable")  # clients without a job

    # 3. Missing occupation
    df["OCCUPATION_TYPE"] = df["OCCUPATION_TYPE"].fillna("Not reported")

    # 4. Housing block: its columns are missing together
    housing = [c for c in df.columns if c.endswith(HOUSING_SUFFIXES)]
    df["HOUSING_MISSING"] = df[housing].isna().all(axis=1).astype(int)

    # 5. Outliers: cap at the TRAIN percentile (the rows are kept)
    for col, cap in caps.items():
        if col in df.columns:
            df[col] = df[col].clip(upper=cap)

    return df


class DataCleaner(BaseEstimator, TransformerMixin):
    """scikit-learn wrapper of :func:`fit_caps` + :func:`clean_data`.

    ``fit`` learns the caps from the data it receives (the training fold) and ``transform``
    applies them, so inside a ``Pipeline`` nothing is ever learned from validation or test rows.
    """

    def __init__(self, columns=None, quantile=CAP_QUANTILE):
        self.columns = columns
        self.quantile = quantile

    def fit(self, X, y=None):
        columns = CAP_COLUMNS if self.columns is None else self.columns
        self.caps_ = fit_caps(X, columns, self.quantile)
        return self

    def transform(self, X):
        return clean_data(X, self.caps_)
