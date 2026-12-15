"""Cross-validation helpers.

Folds are built ONCE: the whole pre-processing is fitted with the training part of each fold
and only applied to its validation part (no leakage). The transformed folds are then reused
to compare many models quickly.
"""
import time

import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.model_selection import StratifiedKFold

from src.pipeline import RANDOM_STATE, build_preprocessing, feature_names, score_all


def make_folds(X, y, n_splits=5, seed=RANDOM_STATE, drop_columns=()):
    """List of dicts with the transformed train / validation parts of every fold."""
    skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    folds = []
    for tr, va in skf.split(X, y):
        pre = build_preprocessing(drop_columns)
        Xtr = pre.fit_transform(X.iloc[tr], y[tr])
        Xva = pre.transform(X.iloc[va])
        folds.append({"Xtr": Xtr.astype("float32"), "ytr": y[tr], "Xva": Xva.astype("float32"),
                      "yva": y[va], "va_idx": va, "features": feature_names(pre)})
    return folds


def cv_evaluate(model, folds, train_score=True):
    """Fit a clone of ``model`` in every fold. Returns (per-fold table, OOF predictions)."""
    rows, oof = [], np.full(sum(len(f["yva"]) for f in folds), np.nan)
    for i, f in enumerate(folds):
        m = clone(model)
        t = time.time()
        m.fit(f["Xtr"], f["ytr"])
        fit_time = time.time() - t
        p = m.predict_proba(f["Xva"])[:, 1]
        oof[f["va_idx"]] = p
        r = {"fold": i, "fit_time": fit_time, **{f"val_{k}": v for k, v in score_all(f["yva"], p).items()}}
        if train_score:
            r["train_roc_auc"] = score_all(f["ytr"], m.predict_proba(f["Xtr"])[:, 1])["roc_auc"]
        rows.append(r)
    return pd.DataFrame(rows), oof
