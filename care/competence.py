"""Competence tracking via rolling rank correlation (Spearman)."""

import numpy as np
import pandas as pd
from scipy.stats import spearmanr


def compute_competence_signals(expert_preds, returns, dates, window=20):
    """Compute 20-day rolling Rank IC for each expert.

    Args:
        expert_preds: (N_experts, N_samples) array of expert predictions
        returns: (N_samples,) array of realized daily returns
        dates: (N_samples,) array of datetime-like objects
        window: rolling window size in trading days (default 20)

    Returns:
        ric_signals: (N_samples, N_experts) array of smoothed rolling Rank IC
    """
    N_exp, N = expert_preds.shape
    df = pd.DataFrame({'date': pd.to_datetime(dates).date, 'ret': returns})
    for i in range(N_exp):
        df[f'pred_{i}'] = expert_preds[i]

    unique_dates = sorted(df['date'].unique())
    daily_ric = {}

    for d in unique_dates:
        mask = df['date'] == d
        if mask.sum() < 10:
            continue
        ric_vals = []
        for i in range(N_exp):
            rho, _ = spearmanr(
                df.loc[mask, f'pred_{i}'].values,
                df.loc[mask, 'ret'].values
            )
            ric_vals.append(rho)
        daily_ric[d] = ric_vals

    result = np.zeros((N, N_exp))
    date_list = list(unique_dates)
    for di, d in enumerate(date_list):
        if di < window:
            continue
        window_dates = date_list[di - window:di]
        accum = np.zeros(N_exp)
        count = 0
        for wd in window_dates:
            if wd in daily_ric:
                accum += np.array(daily_ric[wd])
                count += 1
        if count > 0:
            result[df['date'] == d] = accum / count

    return result


def build_gate_inputs(
    ric_signals, raw_features, volatility, trend_direction,
    use_ric=True, use_raw=True
):
    """Assemble the gate input vector.

    Full CARE: 7 RIC + 2 market + 35 raw = 44 dims
    w/o Competence: 2 market + 35 raw = 37 dims

    Args:
        ric_signals: (N, 7) rolling Rank IC
        raw_features: (N, 35) technical indicators
        volatility: (N,) 20-day volatility
        trend_direction: (N,) trend direction indicator
        use_ric: include competence signals
        use_raw: include raw market features

    Returns:
        gate_input: (N, D) array, D depends on flags
    """
    parts = []
    if use_ric:
        parts.append(ric_signals)
    parts.append(np.column_stack([volatility, trend_direction]))
    if use_raw:
        parts.append(raw_features)
    result = np.column_stack(parts)
    return np.nan_to_num(result, 0.0)
