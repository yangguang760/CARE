# Sample Data: CSI 800 Constituents (500 stocks)

## Source

Real Chinese A-share market data from the CSI 800 universe. Three chronological splits following the paper's methodology.

## Files

| File | Rows | Size | Period |
|------|------|------|--------|
| `train.parquet` | 817,472 | 198 MB | 2015-02-02 to 2022-01-05 |
| `val.parquet` | 180,970 | 51 MB | 2022-01-06 to 2023-07-06 |
| `test.parquet` | 180,951 | 51 MB | 2023-07-07 to 2024-12-31 |

**Total:** 500 stocks, over 1 million rows.

## Format

All files are Apache Parquet with the same schema. One row per stock per trading day.

## Columns

| Column | Type | Description |
|--------|------|-------------|
| `symbol` | string | Stock identifier (e.g., `SH600000`) |
| `datetime` | timestamp | Trading date |
| `returns` | float64 | Daily return (close-to-close) |
| `risk_regime_encoded` | int64 | 0--8, pre-computed regime label from volatility × trend clustering. Used only for the hard-routing ablation baseline. |
| `ma_5_scaled` | float64 | 5-day moving average (cross-sectionally z-scored per day) |
| `ma_10_scaled` | float64 | 10-day moving average |
| `ma_20_scaled` | float64 | 20-day moving average |
| `ma_60_scaled` | float64 | 60-day moving average |
| `ma_ratio_5_scaled` | float64 | Price / MA5 |
| `ma_ratio_10_scaled` | float64 | Price / MA10 |
| `ma_ratio_20_scaled` | float64 | Price / MA20 |
| `ma_ratio_60_scaled` | float64 | Price / MA60 |
| `rsi_14_scaled` | float64 | 14-day Relative Strength Index |
| `macd_scaled` | float64 | MACD line |
| `macd_signal_scaled` | float64 | MACD signal line |
| `macd_hist_scaled` | float64 | MACD histogram |
| `bb_middle_scaled` | float64 | Bollinger Band middle (20-day MA) |
| `bb_upper_scaled` | float64 | Bollinger Band upper |
| `bb_lower_scaled` | float64 | Bollinger Band lower |
| `bb_width_scaled` | float64 | BB width: (upper − lower) / middle |
| `bb_position_scaled` | float64 | Price in BB: (price − lower) / (upper − lower) |
| `volatility_20_scaled` | float64 | 20-day rolling volatility |
| `volatility_60_scaled` | float64 | 60-day rolling volatility |
| `atr_14_scaled` | float64 | 14-day Average True Range |
| `atr_ratio_scaled` | float64 | ATR / price |
| `volume_ma_20_scaled` | float64 | 20-day average volume |
| `volume_ratio_scaled` | float64 | Volume / volume_ma_20 |
| `dollar_volume_scaled` | float64 | Volume × price |
| `price_to_ma20_scaled` | float64 | Price to MA20 distance |
| `price_to_ma60_scaled` | float64 | Price to MA60 distance |
| `ma5_above_ma20_scaled` | float64 | MA5 > MA20 indicator |
| `ma20_above_ma60_scaled` | float64 | MA20 > MA60 indicator |
| `trend_direction_scaled` | float64 | Trend direction |
| `downside_vol_20_scaled` | float64 | 20-day downside volatility |
| `sharpe_20_scaled` | float64 | 20-day rolling Sharpe ratio |
| `drawdown_20_scaled` | float64 | 20-day maximum drawdown |
| `skewness_20_scaled` | float64 | 20-day return skewness |
| `kurtosis_20_scaled` | float64 | 20-day return kurtosis |
| `log_returns_scaled` | float64 | Log daily returns |

**35 feature columns total.** All features are cross-sectionally standardized (z-scored) within each trading day.

## Using Your Own Data

Replace the three parquet files. Requirements:

1. **Chronological splits.** `train.parquet`, `val.parquet`, `test.parquet` must be temporally non-overlapping. Training period must end before validation begins, and validation before testing.
2. **Required columns:** `symbol`, `datetime`, `returns`. For the hard-routing baseline, also include `risk_regime_encoded`.
3. **Feature columns:** All `*_scaled` columns must be cross-sectionally z-scored per trading day.
4. **Missing values:** The code fills NaN feature values with 0.0 (the cross-sectional mean after z-scoring).

## Expected Results

Running `python example/run_example.py` on this data produces:

| Method | IC | RIC | IR | Sharpe |
|--------|-----|-----|-----|--------|
| Global XGBoost | +0.121 | +0.100 | 0.531 | 1.97 |
| EqualWeight (Het) | +0.132 | +0.111 | 0.544 | 2.12 |
| CARE Full | +0.127 | +0.101 | 0.505 | 1.89 |
| w/o Competence Tracking | +0.120 | +0.096 | 0.531 | 1.96 |
| w/o Heterogeneous Experts | +0.126 | +0.106 | 0.502 | 1.94 |
| w/ Explicit Regime Routing | +0.100 | +0.074 | 0.352 | 1.71 |

Note: These numbers use only 500 stocks (27% of the full CSI 800 universe). The paper reports results on all 1,791 stocks. With fewer stocks, competence signals are noisier and gate training has less cross-sectional variation to exploit.
