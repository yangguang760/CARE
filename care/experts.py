"""Heterogeneous and homogeneous expert pools for CARE.

Each expert is trained on a distinct data partition, producing predictions
for all samples across train/val/test splits.
"""

import numpy as np
import pandas as pd
import xgboost as xgb
from sklearn.linear_model import Ridge


def train_heterogeneous_experts(
    X_train, y_train, returns_train, volatility_train, years_train,
    X_val, X_test, random_state=42
):
    """Train 7 heterogeneous experts on complementary data partitions.

    Experts:
      1. Global XGBoost (full training set)
      2. Time-Region XGBoost (2018--2019, trade-war period)
      3. Time-Region XGBoost (2020+, COVID era)
      4. Volatility XGBoost (above-median volatility)
      5. Direction XGBoost: Bull (positive-return days)
      6. Direction XGBoost: Bear (negative-return days)
      7. Ridge Regression (L2-regularized linear model)

    Returns:
        preds_train: (7, N_train) array of expert predictions on training set
        preds_val:   (7, N_val)   array of expert predictions on validation set
        preds_test:  (7, N_test)  array of expert predictions on test set
    """
    xgb_params = dict(
        n_estimators=200, max_depth=6, learning_rate=0.05,
        subsample=0.8, colsample_bytree=0.8,
        random_state=random_state, n_jobs=-1, tree_method='hist'
    )

    preds_train, preds_val, preds_test = [], [], []

    # Expert 1: Global XGBoost
    m = xgb.XGBRegressor(**xgb_params)
    m.fit(X_train, y_train)
    preds_train.append(m.predict(X_train))
    preds_val.append(m.predict(X_val))
    preds_test.append(m.predict(X_test))

    # Experts 2-3: Time-region XGBoost
    yr = years_train.values if hasattr(years_train, 'values') else np.array(years_train)
    for lo, hi in [(2018, 2019), (2020, None)]:
        mask = yr >= lo
        if hi is not None:
            mask = mask & (yr <= hi)
        if mask.sum() < 500:
            # Fallback: train on full data if partition too small
            mask = np.ones(len(y_train), dtype=bool)
        m = xgb.XGBRegressor(**xgb_params)
        m.fit(X_train[mask], y_train[mask])
        preds_train.append(m.predict(X_train))
        preds_val.append(m.predict(X_val))
        preds_test.append(m.predict(X_test))

    # Expert 4: Volatility XGBoost
    med_vol = np.median(volatility_train)
    mask_vol = volatility_train > med_vol
    m = xgb.XGBRegressor(**xgb_params)
    m.fit(X_train[mask_vol], y_train[mask_vol])
    preds_train.append(m.predict(X_train))
    preds_val.append(m.predict(X_val))
    preds_test.append(m.predict(X_test))

    # Experts 5-6: Direction XGBoost
    for mk in [returns_train > 0, returns_train <= 0]:
        m = xgb.XGBRegressor(**xgb_params)
        m.fit(X_train[mk], y_train[mk])
        preds_train.append(m.predict(X_train))
        preds_val.append(m.predict(X_val))
        preds_test.append(m.predict(X_test))

    # Expert 7: Ridge Regression
    m = Ridge(alpha=1.0)
    m.fit(X_train, y_train)
    preds_train.append(m.predict(X_train))
    preds_val.append(m.predict(X_val))
    preds_test.append(m.predict(X_test))

    return (np.array(preds_train), np.array(preds_val), np.array(preds_test))


def train_homogeneous_experts(
    X_train, y_train, volatility_train,
    X_val, X_test, random_state=42
):
    """Train 7 homogeneous XGBoost experts (5 seeds + HiVol + Ridge).

    Returns same shape as train_heterogeneous_experts.
    """
    preds_train, preds_val, preds_test = [], [], []

    # 5 XGBoost with different random seeds
    for sd in [42, 123, 789, 456, 999]:
        xgb_params = dict(
            n_estimators=200, max_depth=6, learning_rate=0.05,
            subsample=0.8, colsample_bytree=0.8,
            random_state=sd, n_jobs=-1, tree_method='hist'
        )
        m = xgb.XGBRegressor(**xgb_params)
        m.fit(X_train, y_train)
        preds_train.append(m.predict(X_train))
        preds_val.append(m.predict(X_val))
        preds_test.append(m.predict(X_test))

    # HiVol XGBoost
    med_vol = np.median(volatility_train)
    xgb_params = dict(
        n_estimators=200, max_depth=6, learning_rate=0.05,
        subsample=0.8, colsample_bytree=0.8,
        random_state=random_state, n_jobs=-1, tree_method='hist'
    )
    m = xgb.XGBRegressor(**xgb_params)
    m.fit(X_train[volatility_train > med_vol], y_train[volatility_train > med_vol])
    preds_train.append(m.predict(X_train))
    preds_val.append(m.predict(X_val))
    preds_test.append(m.predict(X_test))

    # Ridge
    m = Ridge(alpha=1.0)
    m.fit(X_train, y_train)
    preds_train.append(m.predict(X_train))
    preds_val.append(m.predict(X_val))
    preds_test.append(m.predict(X_test))

    return (np.array(preds_train), np.array(preds_val), np.array(preds_test))
