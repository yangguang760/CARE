"""Latent Market Gating network for CARE."""

import numpy as np
import torch
import torch.nn as nn
from scipy.stats import pearsonr


class LatentMarketGate(nn.Module):
    """3-layer MLP gate with softmax output over experts.

    The hidden layers form a learned latent embedding of market conditions,
    shaped by the prediction objective rather than feature-space clustering.

    Args:
        n_input: input dimension (44 for Full CARE)
        n_experts: number of experts to weight (7)
    """

    def __init__(self, n_input, n_experts):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(n_input, 64),
            nn.BatchNorm1d(64),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(64, 32),
            nn.BatchNorm1d(32),
            nn.ReLU(),
            nn.Linear(32, n_experts),
            nn.Softmax(dim=-1),
        )

    def forward(self, x):
        return self.net(x)


def pearson_loss(y_pred, y_true):
    """Negative Pearson correlation loss for gate training."""
    y_pred = y_pred - y_pred.mean()
    y_true = y_true - y_true.mean()
    pred_norm = torch.sqrt((y_pred ** 2).sum() + 1e-8)
    true_norm = torch.sqrt((y_true ** 2).sum() + 1e-8)
    return -(y_pred * y_true).sum() / (pred_norm * true_norm + 1e-8)


def train_gate(
    gate,
    X_train, y_train, expert_preds_train,
    X_val, y_val, expert_preds_val,
    lr=1e-3, weight_decay=1e-4, batch_size=8192,
    max_epochs=50, patience=8, device=None
):
    """Train the latent market gate to maximize Pearson IC.

    All experts are frozen during gate training.

    Args:
        gate: LatentMarketGate instance
        X_train: (N_train, D) gate input features
        y_train: (N_train,) target returns
        expert_preds_train: (N_experts, N_train) expert predictions
        X_val, y_val, expert_preds_val: validation data
        lr: learning rate
        weight_decay: AdamW weight decay
        batch_size: training batch size
        max_epochs: maximum training epochs
        patience: early stopping patience
        device: torch device

    Returns:
        best_val_ic: best validation Pearson IC achieved
    """
    if device is None:
        device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    gate = gate.to(device)
    optimizer = torch.optim.AdamW(
        gate.parameters(), lr=lr, weight_decay=weight_decay
    )

    X_tr_t = torch.FloatTensor(X_train).to(device)
    y_tr_t = torch.FloatTensor(y_train).to(device)
    e_tr_t = torch.FloatTensor(expert_preds_train.T).to(device)
    X_va_t = torch.FloatTensor(X_val).to(device)
    y_va_t = torch.FloatTensor(y_val).to(device)
    e_va_t = torch.FloatTensor(expert_preds_val.T).to(device)

    n_train = len(X_train)
    best_val_ic = -1.0
    best_state = None
    no_improve = 0

    for epoch in range(max_epochs):
        gate.train()
        perm = torch.randperm(n_train)
        for start in range(0, n_train, batch_size):
            idx = perm[start:min(start + batch_size, n_train)]
            weights = gate(X_tr_t[idx])
            ensemble_pred = (weights * e_tr_t[idx]).sum(dim=1)
            loss = pearson_loss(ensemble_pred, y_tr_t[idx])

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

        gate.eval()
        with torch.no_grad():
            val_pred = (gate(X_va_t) * e_va_t).sum(dim=1).cpu().numpy()
            val_ic, _ = pearsonr(val_pred, y_val)

        if val_ic > best_val_ic:
            best_val_ic = val_ic
            best_state = {k: v.cpu().clone() for k, v in gate.state_dict().items()}
            no_improve = 0
        else:
            no_improve += 1

        if no_improve >= patience:
            break

    gate.load_state_dict(best_state)
    gate.eval()
    return best_val_ic


def predict_ensemble(gate, X, expert_preds, device=None):
    """Compute ensemble predictions from trained gate.

    Args:
        gate: trained LatentMarketGate
        X: (N, D) gate input features
        expert_preds: (N_experts, N) expert predictions
        device: torch device

    Returns:
        ensemble_pred: (N,) weighted ensemble predictions
        gate_weights: (N, N_experts) softmax gate weights per sample
    """
    if device is None:
        device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    gate.eval()
    X_t = torch.FloatTensor(X).to(device)
    e_t = torch.FloatTensor(expert_preds.T).to(device)

    with torch.no_grad():
        weights = gate(X_t).cpu().numpy()
        e_np = expert_preds.T if isinstance(expert_preds, np.ndarray) else expert_preds.T.cpu().numpy()
        ensemble = (weights * e_np).sum(axis=1)

    return ensemble, weights
