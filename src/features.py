"""Feature engineering and feature selection for the Home Credit ``application_train`` table.

The input is the output of :func:`src.cleaning.clean_data`. Two kinds of steps exist:

* **Stateless** steps (logs, ratios, row-wise aggregations) use only the values of each row,
  so they cannot leak anything.
* **Fitted** steps (group medians, rare-category lists) are learned **only from the training
  set** in ``fit`` and applied unchanged in ``transform``.

The selection of variables (the ``DROP_*`` lists at the bottom) was decided on the training
set in notebook 03, where every rule is justified.

Typical use inside a modelling pipeline (everything is re-fitted in every CV fold)::

    from sklearn.pipeline import Pipeline
    from src.cleaning import DataCleaner
    from src.features import FeatureBuilder

    Pipeline([("clean", DataCleaner()), ("features", FeatureBuilder()), ...])
"""
import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin

TARGET, ID = "TARGET", "SK_ID_CURR"

# ---------------------------------------------------------------------------
# Definitions used by the feature builders
# ---------------------------------------------------------------------------
LOG_COLUMNS = ["AMT_INCOME_TOTAL", "AMT_CREDIT", "AMT_ANNUITY", "AMT_GOODS_PRICE"]
EXT_SOURCES = ["EXT_SOURCE_1", "EXT_SOURCE_2", "EXT_SOURCE_3"]
BUREAU_REQUESTS = [
    "AMT_REQ_CREDIT_BUREAU_HOUR", "AMT_REQ_CREDIT_BUREAU_DAY", "AMT_REQ_CREDIT_BUREAU_WEEK",
    "AMT_REQ_CREDIT_BUREAU_MON", "AMT_REQ_CREDIT_BUREAU_QRT", "AMT_REQ_CREDIT_BUREAU_YEAR",
]
CONTACT_FLAGS = [
    "FLAG_MOBIL", "FLAG_EMP_PHONE", "FLAG_WORK_PHONE", "FLAG_CONT_MOBILE", "FLAG_PHONE", "FLAG_EMAIL",
]
ADDRESS_MISMATCH_FLAGS = [
    "REG_REGION_NOT_LIVE_REGION", "REG_REGION_NOT_WORK_REGION", "LIVE_REGION_NOT_WORK_REGION",
    "REG_CITY_NOT_LIVE_CITY", "REG_CITY_NOT_WORK_CITY", "LIVE_CITY_NOT_WORK_CITY",
]
# (group column, value column) pairs for the group-relative features
GROUP_PAIRS = {
    "INCOME_VS_OCCUPATION": ("OCCUPATION_TYPE", "AMT_INCOME_TOTAL"),
    "INCOME_VS_ORGANIZATION": ("ORGANIZATION_TYPE", "AMT_INCOME_TOTAL"),
}
MIN_GROUP_SIZE = 30          # groups smaller than this get NaN instead of an unstable median
RARE_MIN_FREQ = 0.005        # categories below 0.5 % of the train set are grouped in "Rare category"
RARE_LABEL = "Rare category"


def _safe_ratio(num, den):
    """num / den with 0 in the denominator -> NaN (never inf)."""
    return (num / den.where(den != 0)).replace([np.inf, -np.inf], np.nan)


def _document_columns(df):
    return [c for c in df.columns if c.startswith("FLAG_DOCUMENT_")]


def categorical_columns(df):
    """Text columns (``object`` in pandas < 3, ``str`` in pandas >= 3)."""
    return df.select_dtypes(exclude="number").columns.tolist()


# ---------------------------------------------------------------------------
# Stateless features
# ---------------------------------------------------------------------------
def add_log_features(df):
    """``LOG_<col> = log(1 + col)`` for the four right-skewed amounts."""
    df = df.copy()
    for col in LOG_COLUMNS:
        df[f"LOG_{col}"] = np.log1p(df[col])
    return df


def add_ratio_features(df):
    """Ratios that describe the burden of the loan and the stability of the client."""
    df = df.copy()
    df["CREDIT_INCOME_RATIO"] = _safe_ratio(df["AMT_CREDIT"], df["AMT_INCOME_TOTAL"])
    df["ANNUITY_INCOME_RATIO"] = _safe_ratio(df["AMT_ANNUITY"], df["AMT_INCOME_TOTAL"])
    df["ANNUITY_CREDIT_RATIO"] = _safe_ratio(df["AMT_ANNUITY"], df["AMT_CREDIT"])   # ~ 1 / term
    df["CREDIT_GOODS_RATIO"] = _safe_ratio(df["AMT_CREDIT"], df["AMT_GOODS_PRICE"])
    df["INCOME_PER_PERSON"] = _safe_ratio(df["AMT_INCOME_TOTAL"], df["CNT_FAM_MEMBERS"])
    df["CHILDREN_RATIO"] = _safe_ratio(df["CNT_CHILDREN"], df["CNT_FAM_MEMBERS"])
    df["EMPLOYED_BIRTH_RATIO"] = _safe_ratio(df["DAYS_EMPLOYED"], df["DAYS_BIRTH"])  # share of life employed
    # share of the observed social circle that defaulted; 0 when nobody was observed (not 0/0 = NaN)
    social = _safe_ratio(df["DEF_30_CNT_SOCIAL_CIRCLE"], df["OBS_30_CNT_SOCIAL_CIRCLE"])
    df["SOCIAL_DEF_RATIO"] = social.where(df["OBS_30_CNT_SOCIAL_CIRCLE"] != 0, 0.0)
    return df


def add_aggregate_features(df):
    """Row-wise aggregations of groups of related columns."""
    df = df.copy()
    ext = df[EXT_SOURCES]
    df["EXT_SOURCE_MEAN"] = ext.mean(axis=1)
    df["EXT_SOURCE_MIN"] = ext.min(axis=1)
    df["EXT_SOURCE_MAX"] = ext.max(axis=1)
    df["EXT_SOURCE_STD"] = ext.std(axis=1)
    df["EXT_SOURCE_MISSING_COUNT"] = ext.isna().sum(axis=1)
    df["DOCUMENT_COUNT"] = df[_document_columns(df)].sum(axis=1)
    df["BUREAU_REQ_TOTAL"] = df[BUREAU_REQUESTS].sum(axis=1, min_count=1)
    df["CONTACT_COUNT"] = df[CONTACT_FLAGS].sum(axis=1)
    df["ADDRESS_MISMATCH_COUNT"] = df[ADDRESS_MISMATCH_FLAGS].sum(axis=1)
    return df


# ---------------------------------------------------------------------------
# Fitted features (learned on TRAIN only)
# ---------------------------------------------------------------------------
def fit_group_medians(train, pairs=GROUP_PAIRS, min_size=MIN_GROUP_SIZE):
    """Median of the value column in each group, computed on the train set."""
    medians = {}
    for name, (group_col, value_col) in pairs.items():
        grouped = train.groupby(group_col)[value_col]
        med, size = grouped.median(), grouped.size()
        medians[name] = med[size >= min_size].to_dict()
    return medians


def add_group_features(df, medians, pairs=GROUP_PAIRS):
    """Value of the client divided by the train median of its group."""
    df = df.copy()
    for name, (group_col, value_col) in pairs.items():
        group_median = df[group_col].map(medians[name]).astype(float)
        df[name] = _safe_ratio(df[value_col], group_median)
    return df


def fit_rare_categories(train, min_freq=RARE_MIN_FREQ):
    """For each text column, the categories seen in at least ``min_freq`` of the train rows."""
    frequent = {}
    for col in categorical_columns(train):
        freq = train[col].value_counts(normalize=True)
        frequent[col] = freq[freq >= min_freq].index.tolist()
    return frequent


def group_rare_categories(df, frequent, label=RARE_LABEL):
    """Replace every category that was rare in train (or unseen) by ``label``. NaN stays NaN."""
    df = df.copy()
    for col, keep in frequent.items():
        if col in df.columns:
            df[col] = df[col].where(df[col].isin(keep) | df[col].isna(), label)
    return df


# ---------------------------------------------------------------------------
# Feature selection: decided on the TRAIN set in notebook 03
# ---------------------------------------------------------------------------
DROP_IDENTIFIERS = [ID, TARGET]
DROP_REDUNDANT = [  # rule 2 (housing _MEDI/_MODE versions) and rule 4 (|Spearman| >= 0.95)
    'AMT_ANNUITY', 'AMT_CREDIT', 'AMT_GOODS_PRICE', 'AMT_INCOME_TOTAL', 'APARTMENTS_MEDI',
    'APARTMENTS_MODE', 'BASEMENTAREA_MEDI', 'BASEMENTAREA_MODE', 'CNT_CHILDREN',
    'COMMONAREA_MEDI', 'COMMONAREA_MODE', 'DEF_30_CNT_SOCIAL_CIRCLE', 'ELEVATORS_MEDI',
    'ELEVATORS_MODE', 'EMPLOYED_BIRTH_RATIO', 'ENTRANCES_MEDI', 'ENTRANCES_MODE',
    'FLAG_EMP_PHONE', 'FLOORSMAX_MEDI', 'FLOORSMAX_MODE', 'FLOORSMIN_MEDI', 'FLOORSMIN_MODE',
    'LANDAREA_MEDI', 'LANDAREA_MODE', 'LIVINGAPARTMENTS_AVG', 'LIVINGAPARTMENTS_MEDI',
    'LIVINGAPARTMENTS_MODE', 'LIVINGAREA_MEDI', 'LIVINGAREA_MODE', 'LOG_AMT_CREDIT',
    'LOG_AMT_INCOME_TOTAL', 'NONLIVINGAPARTMENTS_MEDI', 'NONLIVINGAPARTMENTS_MODE',
    'NONLIVINGAREA_MEDI', 'NONLIVINGAREA_MODE', 'OBS_60_CNT_SOCIAL_CIRCLE',
    'REGION_RATING_CLIENT', 'YEARS_BEGINEXPLUATATION_MEDI', 'YEARS_BEGINEXPLUATATION_MODE',
    'YEARS_BUILD_AVG', 'YEARS_BUILD_MEDI', 'YEARS_BUILD_MODE',
]

DROP_NEAR_CONSTANT = [  # rule 3 (one value in >= 99.9 % of the rows)
    'FLAG_DOCUMENT_10', 'FLAG_DOCUMENT_12', 'FLAG_DOCUMENT_17', 'FLAG_DOCUMENT_19',
    'FLAG_DOCUMENT_2', 'FLAG_DOCUMENT_20', 'FLAG_DOCUMENT_21', 'FLAG_DOCUMENT_4',
    'FLAG_DOCUMENT_7', 'FLAG_MOBIL',
]

DROP_LOW_IMPORTANCE = [  # rule 5 (< 0.05 % of the LightGBM gain; missing-value indicators protected)
    'AMT_REQ_CREDIT_BUREAU_HOUR', 'EMERGENCYSTATE_MODE', 'FLAG_CONT_MOBILE', 'FLAG_DOCUMENT_11',
    'FLAG_DOCUMENT_13', 'FLAG_DOCUMENT_14', 'FLAG_DOCUMENT_15', 'FLAG_DOCUMENT_16',
    'FLAG_DOCUMENT_18', 'FLAG_DOCUMENT_5', 'FLAG_DOCUMENT_6', 'FLAG_DOCUMENT_9', 'FLAG_EMAIL',
    'FONDKAPREMONT_MODE', 'HOUSETYPE_MODE', 'LIVE_CITY_NOT_WORK_CITY',
    'LIVE_REGION_NOT_WORK_REGION', 'NAME_TYPE_SUITE', 'REG_CITY_NOT_WORK_CITY',
    'REG_REGION_NOT_LIVE_REGION', 'REG_REGION_NOT_WORK_REGION',
]


def drop_selected(df):
    """Remove the columns discarded in notebook 03 (missing ones are ignored)."""
    to_drop = DROP_IDENTIFIERS + DROP_REDUNDANT + DROP_NEAR_CONSTANT + DROP_LOW_IMPORTANCE
    return df.drop(columns=to_drop, errors="ignore")


# ---------------------------------------------------------------------------
# One object that does everything
# ---------------------------------------------------------------------------
class FeatureBuilder(BaseEstimator, TransformerMixin):
    """Builds every engineered feature and applies the feature selection.

    ``fit`` learns, from the training data only, the group medians and the list of frequent
    categories. ``transform`` then creates the features and drops the discarded columns.
    The output is a DataFrame; missing values are **not** imputed here (that is the job of the
    modelling pipeline, which fits the imputer on the training data).

    Parameters
    ----------
    select : bool, default True
        Apply the feature selection (``drop_selected``). With ``False`` all the original and
        engineered columns are returned (only the identifier and the target are removed).
    """

    def __init__(self, select=True, min_freq=RARE_MIN_FREQ):
        self.select = select
        self.min_freq = min_freq

    def fit(self, X, y=None):
        self.group_medians_ = fit_group_medians(X)
        self.frequent_categories_ = fit_rare_categories(X, self.min_freq)
        return self

    def transform(self, X):
        # group-relative features first: their medians were fitted on the ORIGINAL categories
        df = add_group_features(X, self.group_medians_)
        df = add_log_features(df)
        df = add_ratio_features(df)
        df = add_aggregate_features(df)
        # the rare categories are grouped last, so the steps above never see "Other"
        df = group_rare_categories(df, self.frequent_categories_)
        if self.select:
            return drop_selected(df)
        return df.drop(columns=DROP_IDENTIFIERS, errors="ignore")
