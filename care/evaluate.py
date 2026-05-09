"""Evaluation metrics for stock return prediction ensembles."""

import numpy as np
import pandas as pd
from scipy.stats import pearsonr, spearmanr


def met(predictions, targets, dates):
    """Compute all evaluation metrics.

    Args:
        predictions: (N,) array of predicted returns
        targets: (N,) array of true forward returns
        dates: (N,) array of datetime-like objects

    Returns:
        ic: Pearson correlation
        ric: Spearman rank correlation
        mean_daily_ic: mean of per-day IC
        ir: Information Ratio (mean daily IC / std daily IC)
        sharpe: annualized Sharpe of top-vs-bottom quintile long-short
    """
    # IC and Rank IC
    ic, _ = pearsonr(predictions, targets)
    ric, _ = spearmanr(predictions, targets)

    # Daily IC and IR
    df = pd.DataFrame({
        'date': pd.to_datetime(dates).date,
        'pred': predictions,
        'target': targets,
    })
    daily_ics = []
    for _, g in df.groupby('date'):
        if len(g) >= 10:
            ic_d, _ = pearsonr(g['pred'].values, g['target'].values)
            daily_ics.append(ic_d)

    daily_ics = np.array(daily_ics)
    mean_daily_ic = np.mean(daily_ics)
    ir = mean_daily_ic / np.std(daily_ics) if np.std(daily_ics) > 0 else 0.0

    # Long-short Sharpe (top vs bottom quintile)
    long_short_returns = []
    for _, g in df.groupby('date'):
        if len(g) >= 20:
            g = g.copy()
            g['rank'] = g['pred'].rank()
            n = len(g)
            top_ret = g[g['rank'] > 0.8 * n]['target'].mean()
            bot_ret = g[g['rank'] <= 0.2 * n]['target'].mean()
            long_short_returns.append(top_ret - bot_ret)

    long_short_returns = np.array(long_short_returns)
    if np.std(long_short_returns) > 0:
        sharpe = (np.mean(long_short_returns) / np.std(long_short_returns)
                  * np.sqrt(252 / 5))
    else:
        sharpe = 0.0

    return ic, ric, mean_daily_ic, ir, sharpe


def evaluate_ensemble(gate, X, expert_preds, targets, dates, device=None):
    """Evaluate a trained gate ensemble.

    Returns:
        dict with keys: ic, ric, mean_daily_ic, ir, sharpe
    """
    from .gate import predict_ensemble
    preds, weights = predict_ensemble(gate, X, expert_preds, device)
    ic, ric, mean_ic, ir, sharpe = met(preds, targets, dates)
    return {
        'ic': ic, 'ric': ric, 'mean_daily_ic': mean_ic,
        'ir': ir, 'sharpe': sharpe,
        'predictions': preds, 'weights': weights,
    }
