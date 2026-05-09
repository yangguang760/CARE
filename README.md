<div align="center">
  <h1>CARE</h1>
  <h3>Competence-Aware Routing Ensemble</h3>

  [![Python](https://img.shields.io/badge/python-3.10%2B-blue)](https://www.python.org/)
  [![License](https://img.shields.io/badge/license-MIT-green)](LICENSE)
  <p>
    <b>Do not model the market. Model your models.</b><br>
  </p>

  [**中文文档**](README_cn.md)
</div>

---

## What is CARE?

CARE is a method for combining multiple stock return prediction models under non-stationary market conditions. Instead of the standard two-stage approach---cluster the market into regimes, then assign one model per regime---CARE takes a simpler path:

1. **Build diverse experts.** Train XGBoost models on different data slices (time periods, volatility levels, market directions) plus a Ridge regression.
2. **Track their competence.** Maintain a 20-day rolling window of each expert's rank correlation with realized returns.
3. **Let a neural gate learn.** A lightweight MLP consumes the competence signals and outputs softmax weights over experts. The gate is trained end-to-end to maximize predictive correlation.

The gate never sees a regime label. It discovers whom to trust from prediction quality alone.

![CARE Architecture](care.jpg)

## Quick Start

### Installation

```bash
git clone https://github.com/anonymous/care.git
cd care
pip install -r requirements.txt
```

### Run the Example

```bash
python example/run_example.py
```

This runs the full CARE ablation study on real CSI 800 data (500 stocks): 7 heterogeneous experts, competence tracking, gate training, and all four method variants. Outputs a results table and saves `results.csv`.

## Project Structure

```
care/
├── care/                     # Core library
│   ├── __init__.py
│   ├── experts.py            # Heterogeneous and homogeneous expert training
│   ├── competence.py         # Rolling RankIC computation and gate input assembly
│   ├── gate.py               # LatentMarketGate network and training loop
│   ├── evaluate.py           # Evaluation metrics (IC, RIC, IR, Sharpe)
│   └── ablation.py           # Full 4-method ablation pipeline
├── example/
│   └── run_example.py        # Runnable example with synthetic data
├── data/
│   └── sample/               # Sample data directory
├── results/                  # Output directory
├── requirements.txt
├── README.md
└── README_cn.md
```

## Using CARE on Your Own Data

```python
from care.ablation import run_ablation

# Prepare your data as numpy arrays:
#   X: (N, 35) technical indicators
#   y: (N,) 5-day forward returns
#   returns: (N,) daily returns
#   volatility: (N,) 20-day rolling volatility
#   trend: (N,) trend direction indicator
#   years: (N,) year of each sample
#   dates: (N,) datetime objects
#   risk: (N,) pre-computed regime labels (for the hard-routing baseline only)

results = run_ablation(
    X_train, y_train, returns_train, volatility_train,
    trend_train, years_train, dates_train,
    X_val, y_val, returns_val, volatility_val,
    trend_val, dates_val, risk_val,
    X_test, y_test, returns_test, volatility_test,
    trend_test, dates_test, risk_test,
    verbose=True,
)

# results is a list of dicts, each containing method name and metrics
```

Or use individual components:

```python
from care.experts import train_heterogeneous_experts
from care.competence import compute_competence_signals, build_gate_inputs
from care.gate import LatentMarketGate, train_gate, predict_ensemble
from care.evaluate import met

# 1. Train experts
preds_train, preds_val, preds_test = train_heterogeneous_experts(...)

# 2. Compute competence signals
ric = compute_competence_signals(preds_train, returns, dates)

# 3. Build gate input
X_gate = build_gate_inputs(ric, raw_features, volatility, trend)

# 4. Train gate
gate = LatentMarketGate(n_input=X_gate.shape[1], n_experts=7)
train_gate(gate, X_gate, y, preds_train, X_val, y_val, preds_val)

# 5. Predict and evaluate
ensemble_preds, weights = predict_ensemble(gate, X_test, preds_test)
metrics = met(ensemble_preds, y_test, dates_test)
```

## How It Works

### The Three Pillars

**Heterogeneous Experts.** Seven base models trained on complementary data partitions. Three XGBoost models specialize by time period (full dataset, 2018--2019 trade-war era, 2020+ COVID era). Two specialize by market condition (high-volatility stocks, bull/bear days). One Ridge regression provides globally smooth, linear predictions that complement the piecewise-constant tree outputs.

**Competence Tracking.** For each expert, we compute a daily rank correlation between its predictions and realized returns, then smooth over a 20-day window. The result is a 7-dimensional vector \(\bar{\mathbf{c}}_t\) that answers: how good has each expert been recently? This signal is backward-looking, model-agnostic, and cheap to compute.

**Latent Market Gating.** A 3-layer MLP (44→64→32→7, with BatchNorm, ReLU, Dropout, Softmax) consumes the competence signals, raw features, and market context. It outputs a probability distribution over experts. The gate is trained to maximize Pearson IC on a validation set. Its hidden layers form a learned latent embedding of market conditions where proximity means "calls for similar expert mixtures."

### Ablation Design

Each ablation removes exactly one component while holding everything else constant:

| Variant | Gate Input | Experts | What Changed |
|---------|-----------|---------|-------------|
| CARE Full | 7 RIC + 2 mkt + 35 raw (44 dims) | 7 heterogeneous | — |
| w/o Competence | 2 mkt + 35 raw (37 dims) | 7 heterogeneous | Removed RIC signals |
| w/o Het Experts | 7 RIC + 2 mkt + 35 raw (44 dims) | 7 homogeneous | Replaced expert pool |
| w/ Explicit Regime | No gate | 7 heterogeneous | Hard regime assignment |

## License

MIT License. See [LICENSE](LICENSE) for details.
