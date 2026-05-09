"""CARE: Competence-Aware Routing Ensemble for non-stationary stock return prediction."""

from .experts import train_heterogeneous_experts, train_homogeneous_experts
from .competence import compute_competence_signals, build_gate_inputs
from .gate import LatentMarketGate, train_gate, predict_ensemble
from .evaluate import evaluate_ensemble, met
from .ablation import run_ablation

__version__ = "1.0.0"
