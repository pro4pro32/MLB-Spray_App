"""
common/model.py
================
Hit-probability model, shared by the "Hit Probability Model" page and the
"Team View" page (both call the same @st.cache_resource function, so a
given train/test split is only trained once per session no matter which
page loads first).

WHY THIS IS LEAVE-ONE-SEASON-OUT, NOT A FIXED TRAINING WINDOW
----------------------------------------------------------------
The original app let the user pick *any* years — including the season
being displayed — for BOTH training and evaluation in the same
multiselect. That's a classic temporal leak: if 2025 is in the training
set, of course the model "predicts" 2025 well, it already saw it.

The fix here is leave-one-season-out: the user picks ONE season to hold
out and evaluate ("test year"). The model is trained on every OTHER
available season automatically — pick 2025 as the test year and it trains
on 2015-2024; pick 2023 and it trains on every available year except 2023
(including 2024 and 2025). The held-out season is never in the training
set, whichever one you choose, so the AUC reported on it is always a
genuine out-of-sample number rather than a fixed in-sample/out-of-sample
split baked into the code.
"""
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st
import xgboost as xgb
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import train_test_split

from common.data_loader import load_years

MODEL_FEATURES = ["launch_speed", "launch_angle", "spray_angle", "stand_num"]
MAX_TRAIN_ROWS = 400_000


def train_years_excluding(test_year: int, available_years: list) -> tuple:
    """All available seasons except the one being held out for evaluation."""
    return tuple(y for y in sorted(available_years) if y != test_year)


def add_stand_num(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df["stand_num"] = (df["stand"] == "R").astype(float)
    return df


def safe_dropna(df: pd.DataFrame, cols: list) -> pd.DataFrame:
    existing = [c for c in cols if c in df.columns]
    return df.dropna(subset=existing)


def _prep_model_frame(df: pd.DataFrame) -> pd.DataFrame:
    req = ["launch_speed", "launch_angle", "spray_angle", "stand", "is_hit"]
    df_m = safe_dropna(df, req)
    df_m = add_stand_num(df_m)
    df_m = df_m.dropna(subset=["is_hit"])
    df_m["is_hit"] = df_m["is_hit"].astype(int)
    return df_m


@st.cache_resource(show_spinner=False)
def train_xgb(train_years: tuple):
    """
    Trains on exactly `train_years` (the full set of available seasons
    minus whichever one the user chose to hold out) and reports an
    in-sample test AUC from a 15% held-out split of THAT training data —
    a sanity check on the fit, not a generalization metric. For the real
    generalization number, see evaluate_out_of_sample() below, run on the
    season that was excluded from train_years entirely.

    Cached on `train_years`: switching the held-out test year changes this
    tuple, so it correctly retrains — that's the cost of doing a genuine
    leave-one-out check rather than reusing a stale model. Picking the
    same test year again (by you or the Team View page) reuses the cache.
    """
    df_all, _ = load_years(train_years)
    if df_all.empty or "is_hit" not in df_all.columns:
        return None, None, 0

    df_m = _prep_model_frame(df_all)
    if len(df_m) == 0:
        return None, None, 0

    if len(df_m) > MAX_TRAIN_ROWS:
        df_m = df_m.groupby("is_hit", group_keys=False).apply(
            lambda g: g.sample(int(MAX_TRAIN_ROWS * len(g) / len(df_m)), random_state=42)
        )

    X = df_m[MODEL_FEATURES].values
    y = df_m["is_hit"].values

    X_tr, X_te, y_tr, y_te = train_test_split(
        X, y, test_size=0.15, random_state=42, stratify=y
    )
    model = xgb.XGBClassifier(
        n_estimators=150,
        max_depth=5,
        learning_rate=0.08,
        subsample=0.8,
        colsample_bytree=0.8,
        min_child_weight=20,
        tree_method="hist",
        device="cpu",
        eval_metric="logloss",
        random_state=42,
        n_jobs=-1,
        verbosity=0,
    )
    model.fit(X_tr, y_tr)
    in_sample_auc = roc_auc_score(y_te, model.predict_proba(X_te)[:, 1])
    return model, in_sample_auc, len(df_m)


def predict_df(model, df: pd.DataFrame) -> np.ndarray:
    """Batch prediction — fully vectorised, no Python-level loops."""
    df2 = add_stand_num(df).reset_index(drop=True)
    valid_mask = df2[MODEL_FEATURES].notna().all(axis=1)
    result = np.full(len(df2), np.nan)
    if valid_mask.sum() == 0:
        return result
    result[valid_mask.values] = model.predict_proba(
        df2.loc[valid_mask, MODEL_FEATURES].values
    )[:, 1]
    return result


def evaluate_out_of_sample(model, test_year: int):
    """
    The headline honesty check: load the season that was excluded from
    training entirely, run the already-trained model on it, and report
    AUC there. If this number is close to the in-sample test AUC, the
    model generalizes to that season; if it's much lower, that's a real
    (and worth showing) sign of overfitting.
    """
    df_app, missing = load_years((test_year,))
    if df_app.empty or "is_hit" not in df_app.columns:
        return None, 0, df_app

    df_m = _prep_model_frame(df_app)
    if len(df_m) == 0:
        return None, 0, df_app

    preds = model.predict_proba(df_m[MODEL_FEATURES].values)[:, 1]
    try:
        auc = roc_auc_score(df_m["is_hit"].values, preds)
    except ValueError:
        auc = None  # e.g. only one class present in a tiny sample
    return auc, len(df_m), df_app

