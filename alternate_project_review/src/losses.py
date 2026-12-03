"""
losses.py - MSE, Huber, HRV-aware, and pinball (quantile) losses.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


# ── Base losses ───────────────────────────────────────────────────────────────
mse_loss   = nn.MSELoss()
huber_loss = nn.HuberLoss(delta=1.0)   # ~L1 for large errors, MSE for small


# ── HRV-aware loss ────────────────────────────────────────────────────────────
# Physiology note: RMSSD captures short-term vagal tone, SDNN captures overall
# variability. Penalising errors in these differentiable surrogates encourages
# the model to preserve beat-to-beat dynamics, not just minimise mean error.
#
# We apply HRV terms only when H >= 5, because with H=1 we have a single-step
# prediction per sample and batch-level std would conflate patients, making the
# term meaningless. For H >= 5 each prediction is already a mini-segment.
def hrv_aware_loss(pred: torch.Tensor, target: torch.Tensor,
                   lam: float = 0.1, horizon: int = 1,
                   base: str = "mse") -> torch.Tensor:
    """
    pred, target : (B, H)
    base         : 'mse' or 'huber'
    Returns scalar loss.
    """
    base_fn = mse_loss if base == "mse" else huber_loss
    loss = base_fn(pred, target)

    if horizon >= 5:
        # differentiable SDNN surrogate: std of predictions along H dim
        sdnn_pred  = pred.std(dim=-1)
        sdnn_true  = target.std(dim=-1)

        # differentiable RMSSD surrogate: RMS of successive differences
        diff_pred  = pred[:, 1:] - pred[:, :-1]
        diff_true  = target[:, 1:] - target[:, :-1]
        rmssd_pred = (diff_pred ** 2).mean(dim=-1).sqrt()
        rmssd_true = (diff_true ** 2).mean(dim=-1).sqrt()

        hrv_term = (torch.abs(sdnn_pred  - sdnn_true ).mean() +
                    torch.abs(rmssd_pred - rmssd_true).mean())
        loss = loss + lam * hrv_term

    return loss


# ── Pinball (quantile) loss ───────────────────────────────────────────────────
# Standard asymmetric L1 loss for quantile regression.
# Quantiles are assumed to be [0.10, 0.50, 0.90] along dim=-1.
QUANTILES = torch.tensor([0.10, 0.50, 0.90])

def pinball_loss(pred_q: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    """
    pred_q : (B, H, 3)   – predictions at q10, q50, q90
    target : (B, H)
    Returns scalar pinball loss averaged over all quantiles.
    """
    q = QUANTILES.to(pred_q.device)                 # (3,)
    target_exp = target.unsqueeze(-1).expand_as(pred_q)  # (B, H, 3)
    err = target_exp - pred_q
    # pinball: q * max(e, 0) + (1-q) * max(-e, 0)
    loss = torch.max(q * err, (q - 1) * err).mean()
    return loss


# ── Dispatcher ────────────────────────────────────────────────────────────────
def get_loss_fn(name: str, lam: float = 0.1, horizon: int = 1):
    """
    Returns a callable loss(pred, target) → scalar.
    name: 'mse' | 'huber' | 'hrv' | 'quantile'
    """
    if name == "mse":
        return mse_loss
    if name == "huber":
        return huber_loss
    if name == "hrv":
        return lambda p, t: hrv_aware_loss(p, t, lam=lam, horizon=horizon, base="mse")
    if name == "quantile":
        return pinball_loss
    raise ValueError(f"Unknown loss: {name}")


if __name__ == "__main__":
    B, H = 8, 10
    pred   = torch.randn(B, H)
    target = torch.randn(B, H)
    pred_q = torch.randn(B, H, 3)

    print("MSE     :", mse_loss(pred, target).item())
    print("Huber   :", huber_loss(pred, target).item())
    print("HRV(H=1):", hrv_aware_loss(pred[:,:1], target[:,:1], horizon=1).item())
    print("HRV(H=10):", hrv_aware_loss(pred, target, horizon=10).item())
    print("Pinball :", pinball_loss(pred_q, target).item())
