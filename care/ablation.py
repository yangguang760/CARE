"""Full 4-method ablation study for CARE.

Runs: CARE Full, w/o Competence Tracking, w/o Heterogeneous Experts,
      and w/ Explicit Regime Routing.
"""

import numpy as np
import pandas as pd
import torch
from scipy.stats import pearsonr

from .experts import train_heterogeneous_experts, train_homogeneous_experts
from .competence import (
    compute_competence_signals, build_gate_inputs
)
from .gate import LatentMarketGate, train_gate, predict_ensemble
from .evaluate import met


def run_ablation(
    X_train, y_train, returns_train, volatility_train,
    trend_train, years_train, dates_train,
    X_val, y_val, returns_val, volatility_val,
    trend_val, dates_val, risk_val,
    X_test, y_test, returns_test, volatility_test,
    trend_test, dates_test, risk_test,
    feature_names=None,
    seed=42, device=None, verbose=True
):
    """Run the full CARE ablation study on one universe.

    Returns a list of dicts, each containing method name and metrics.
    """
    if device is None:
        device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    np.random.seed(seed)
    torch.manual_seed(seed)

    if verbose:
        print(f"Train: {len(X_train)} samples, Test: {len(X_test)} samples")

    # ---- Train Experts ----
    het_train, het_val, het_test = train_heterogeneous_experts(
        X_train, y_train, returns_train, volatility_train, years_train,
        X_val, X_test, random_state=seed
    )
    N_het = len(het_train)
    if verbose:
        print(f"  {N_het} heterogeneous experts trained")

    homo_train, homo_val, homo_test = train_homogeneous_experts(
        X_train, y_train, volatility_train,
        X_val, X_test, random_state=seed
    )
    N_homo = len(homo_train)
    if verbose:
        print(f"  {N_homo} homogeneous experts trained")

    # ---- Baselines ----
    results = []

    # Global XGBoost (first hetero expert)
    ic_g = met(het_test[0], y_test, dates_test)
    results.append({
        'method': 'Global XGBoost',
        'IC': ic_g[0], 'RIC': ic_g[1], 'IR': ic_g[3], 'SH': ic_g[4],
    })

    # Equal-Weight (Heterogeneous)
    ic_eh = met(het_test.mean(0), y_test, dates_test)
    results.append({
        'method': 'EqualWeight (Het)',
        'IC': ic_eh[0], 'RIC': ic_eh[1], 'IR': ic_eh[3], 'SH': ic_eh[4],
    })

    # Equal-Weight (Homogeneous)
    ic_eo = met(homo_test.mean(0), y_test, dates_test)
    results.append({
        'method': 'EqualWeight (Hom)',
        'IC': ic_eo[0], 'RIC': ic_eo[1], 'IR': ic_eo[3], 'SH': ic_eo[4],
    })

    if verbose:
        print(f"  Global XGBoost IC={ic_g[0]:.4f}")
        print(f"  EqualWeight (Het) IC={ic_eh[0]:.4f}")
        print(f"  EqualWeight (Hom) IC={ic_eo[0]:.4f}")

    # ---- Compute Competence Signals ----
    ric_h_train = compute_competence_signals(het_train, returns_train, dates_train)
    ric_h_val = compute_competence_signals(het_val, returns_val, dates_val)
    ric_h_test = compute_competence_signals(het_test, returns_test, dates_test)

    ric_o_train = compute_competence_signals(homo_train, returns_train, dates_train)
    ric_o_val = compute_competence_signals(homo_val, returns_val, dates_val)
    ric_o_test = compute_competence_signals(homo_test, returns_test, dates_test)

    if verbose:
        print("  Competence signals computed")

    # ---- CARE Full: 7RIC + 2mkt + 35raw = 44 dims, hetero experts ----
    Xf_tr = build_gate_inputs(ric_h_train, X_train, volatility_train, trend_train, True, True)
    Xf_va = build_gate_inputs(ric_h_val, X_val, volatility_val, trend_val, True, True)
    Xf_te = build_gate_inputs(ric_h_test, X_test, volatility_test, trend_test, True, True)

    gate_full = LatentMarketGate(n_input=Xf_tr.shape[1], n_experts=N_het)
    train_gate(gate_full, Xf_tr, y_train, het_train, Xf_va, y_val, het_val, device=device)
    preds_full, _ = predict_ensemble(gate_full, Xf_te, het_test, device=device)
    ic_full = met(preds_full, y_test, dates_test)
    results.append({
        'method': 'CARE Full',
        'IC': ic_full[0], 'RIC': ic_full[1], 'IR': ic_full[3], 'SH': ic_full[4],
    })
    if verbose:
        print(f"  CARE Full IC={ic_full[0]:.4f} (dim={Xf_tr.shape[1]})")

    # ---- w/o Competence Tracking: 2mkt + 35raw = 37 dims, hetero experts ----
    Xc_tr = build_gate_inputs(None, X_train, volatility_train, trend_train, False, True)
    Xc_va = build_gate_inputs(None, X_val, volatility_val, trend_val, False, True)
    Xc_te = build_gate_inputs(None, X_test, volatility_test, trend_test, False, True)

    gate_no_comp = LatentMarketGate(n_input=Xc_tr.shape[1], n_experts=N_het)
    train_gate(gate_no_comp, Xc_tr, y_train, het_train, Xc_va, y_val, het_val, device=device)
    preds_nc, _ = predict_ensemble(gate_no_comp, Xc_te, het_test, device=device)
    ic_nc = met(preds_nc, y_test, dates_test)
    results.append({
        'method': 'w/o Competence Tracking',
        'IC': ic_nc[0], 'RIC': ic_nc[1], 'IR': ic_nc[3], 'SH': ic_nc[4],
    })
    if verbose:
        print(f"  w/o Competence IC={ic_nc[0]:.4f} (dim={Xc_tr.shape[1]})")

    # ---- w/o Heterogeneous Experts: 7RIC + 2mkt + 35raw = 44 dims, homo experts ----
    Xh_tr = build_gate_inputs(ric_o_train, X_train, volatility_train, trend_train, True, True)
    Xh_va = build_gate_inputs(ric_o_val, X_val, volatility_val, trend_val, True, True)
    Xh_te = build_gate_inputs(ric_o_test, X_test, volatility_test, trend_test, True, True)

    gate_homo = LatentMarketGate(n_input=Xh_tr.shape[1], n_experts=N_homo)
    train_gate(gate_homo, Xh_tr, y_train, homo_train, Xh_va, y_val, homo_val, device=device)
    preds_nh, _ = predict_ensemble(gate_homo, Xh_te, homo_test, device=device)
    ic_nh = met(preds_nh, y_test, dates_test)
    results.append({
        'method': 'w/o Heterogeneous Experts',
        'IC': ic_nh[0], 'RIC': ic_nh[1], 'IR': ic_nh[3], 'SH': ic_nh[4],
    })
    if verbose:
        print(f"  w/o Het Experts IC={ic_nh[0]:.4f} (dim={Xh_tr.shape[1]})")

    # ---- w/ Explicit Regime Routing: no gate, hard regime assignment ----
    hr_test_preds = np.zeros(len(y_test))
    risk_train = y_train  # placeholder -- use risk_regime_encoded if available
    # Use volatility+trend based regime labels if risk_regime not provided
    if risk_val is not None and risk_test is not None:
        for r in sorted(np.unique(risk_val)):
            mask_val_r = risk_val == r
            if mask_val_r.sum() < 100:
                continue
            best_expert = -1
            best_ic = -1
            for e in range(N_het):
                preds_r = het_val[e][mask_val_r]
                targets_r = y_val[mask_val_r]
                if len(preds_r) < 10:
                    continue
                ic_r, _ = pearsonr(preds_r, targets_r)
                if ic_r > best_ic:
                    best_ic = ic_r
                    best_expert = e
            if best_expert < 0:
                continue
            mask_test_r = risk_test == r
            if mask_test_r.sum() > 0:
                hr_test_preds[mask_test_r] = het_test[best_expert][mask_test_r]
    ic_hr = met(hr_test_preds, y_test, dates_test)
    results.append({
        'method': 'w/ Explicit Regime Routing',
        'IC': ic_hr[0], 'RIC': ic_hr[1], 'IR': ic_hr[3], 'SH': ic_hr[4],
    })
    if verbose:
        print(f"  w/ Explicit Regime IC={ic_hr[0]:.4f}")

    return results
