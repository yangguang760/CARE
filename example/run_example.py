#!/usr/bin/env python3
"""CARE: Competence-Aware Routing Ensemble — Runnable Example

Loads real CSI 800 sample data (300 stocks, Jul--Dec 2024) and runs
the full CARE ablation study.

Usage:
    python example/run_example.py
    python example/run_example.py --data path/to/custom.parquet

Requirements: pip install -r requirements.txt
"""

import sys
import os
import argparse
import numpy as np
import pandas as pd

# Add project root to path
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from care.ablation import run_ablation

# 35 technical indicators used by CARE
FEATURE_COLS = [
    'ma_5_scaled', 'ma_10_scaled', 'ma_20_scaled', 'ma_60_scaled',
    'ma_ratio_5_scaled', 'ma_ratio_10_scaled', 'ma_ratio_20_scaled', 'ma_ratio_60_scaled',
    'rsi_14_scaled', 'macd_scaled', 'macd_signal_scaled', 'macd_hist_scaled',
    'bb_middle_scaled', 'bb_upper_scaled', 'bb_lower_scaled', 'bb_width_scaled',
    'bb_position_scaled', 'volatility_20_scaled', 'volatility_60_scaled',
    'atr_14_scaled', 'atr_ratio_scaled', 'volume_ma_20_scaled', 'volume_ratio_scaled',
    'dollar_volume_scaled', 'price_to_ma20_scaled', 'price_to_ma60_scaled',
    'ma5_above_ma20_scaled', 'ma20_above_ma60_scaled', 'trend_direction_scaled',
    'downside_vol_20_scaled', 'sharpe_20_scaled', 'drawdown_20_scaled',
    'skewness_20_scaled', 'kurtosis_20_scaled', 'log_returns_scaled',
]


def load_and_prepare(data_dir):
    """Load train/val/test splits, compute forward returns.

    Each split is a separate parquet file: train.parquet, val.parquet, test.parquet

    Returns:
        (X_tr, y_tr, ...), (X_va, y_va, ...), (X_te, y_te, ...)
    """
    splits = {}
    for name in ['train', 'val', 'test']:
        df = pd.read_parquet(os.path.join(data_dir, f'{name}.parquet'))
        df['datetime'] = pd.to_datetime(df['datetime'])

        # Compute 5-day cumulative forward return
        df = df.sort_values(['symbol', 'datetime'])
        df['y'] = (df.groupby('symbol')['returns']
                   .transform(lambda x: x.shift(-1)
                              .rolling(5).apply(lambda r: (1 + r).prod() - 1)
                              .shift(-4)))
        df = df.dropna(subset=['y'])
        splits[name] = df

    df_train, df_val, df_test = splits['train'], splits['val'], splits['test']

    def prep(subset):
        X = subset[FEATURE_COLS].fillna(0.0).values.astype(np.float32)
        y = subset['y'].values.astype(np.float32)
        ret = subset['returns'].values.astype(np.float32)
        vol = subset['volatility_20_scaled'].values.astype(np.float32)
        trend = subset['trend_direction_scaled'].values.astype(np.float32)
        yrs = pd.to_datetime(subset['datetime']).dt.year.values
        dates_arr = subset['datetime'].values
        risk = (subset['risk_regime_encoded'].values
                if 'risk_regime_encoded' in subset.columns
                else np.zeros(len(subset), dtype=int))
        return X, y, ret, vol, trend, yrs, dates_arr, risk

    return prep(df_train), prep(df_val), prep(df_test)


def main():
    parser = argparse.ArgumentParser(description='CARE ablation example')
    parser.add_argument('--data', type=str, default=None,
                        help='Path to directory containing train/val/test.parquet')
    args = parser.parse_args()

    data_dir = args.data or os.path.join(
        os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
        'data', 'sample'
    )

    print("=" * 60)
    print("  CARE: Competence-Aware Routing Ensemble")
    print("  Real Data Example — CSI 800 (500 stocks)")
    print("=" * 60)

    # Load data
    print(f"\n[1/4] Loading data from {data_dir}...")
    df_preview = pd.read_parquet(os.path.join(data_dir, 'train.parquet'))
    print(f"  {df_preview.symbol.nunique()} stocks in training set")

    (X_tr, y_tr, ret_tr, vol_tr, trend_tr, yrs_tr, dates_tr, risk_tr), \
        (X_va, y_va, ret_va, vol_va, trend_va, _, dates_va, risk_va), \
        (X_te, y_te, ret_te, vol_te, trend_te, _, dates_te, risk_te) \
        = load_and_prepare(data_dir)

    print(f"  Train: {len(X_tr)} samples, {len(np.unique(y_tr))} target values")
    print(f"  Val:   {len(X_va)} samples")
    print(f"  Test:  {len(X_te)} samples")
    print(f"  Features: {X_tr.shape[1]} indicators")

    # Run ablation
    print("\n[2/4] Training experts and running ablation...")
    results = run_ablation(
        X_tr, y_tr, ret_tr, vol_tr, trend_tr, yrs_tr, dates_tr,
        X_va, y_va, ret_va, vol_va, trend_va, dates_va, risk_va,
        X_te, y_te, ret_te, vol_te, trend_te, dates_te, risk_te,
        verbose=True,
    )

    # Print results
    print("\n[3/4] Results:")
    print("-" * 60)
    print(f"  {'Method':<30} {'IC':>7} {'RIC':>7} {'IR':>6} {'SH':>7}")
    print("-" * 60)
    for r in results:
        marker = "  <--" if r['method'] == 'CARE Full' else ""
        print(f"  {r['method']:<30} {r['IC']:+.4f} {r['RIC']:+.4f} "
              f"{r['IR']:.3f} {r['SH']:.2f}{marker}")

    # Ablation analysis
    d = {r['method']: r['IC'] for r in results}
    print(f"\n[4/4] Ablation Analysis:")
    if all(k in d for k in ['CARE Full', 'w/ Explicit Regime Routing']):
        delta = d['CARE Full'] - d['w/ Explicit Regime Routing']
        print(f"  Latent Gating (vs Hard Regime): {delta:+.4f} IC")
    if all(k in d for k in ['CARE Full', 'w/o Competence Tracking']):
        delta = d['CARE Full'] - d['w/o Competence Tracking']
        print(f"  Competence Tracking (vs Market):  {delta:+.4f} IC")
    if all(k in d for k in ['CARE Full', 'w/o Heterogeneous Experts']):
        delta = d['CARE Full'] - d['w/o Heterogeneous Experts']
        print(f"  Heterogeneous Experts (vs Homo):  {delta:+.4f} IC")

    # Save
    out_path = os.path.join(os.path.dirname(__file__), '..', 'results', 'results.csv')
    pd.DataFrame(results).to_csv(out_path, index=False)
    print(f"\nResults saved to results/results.csv")


if __name__ == '__main__':
    main()
