"""Loss functions for the two training phases (Appendix B)."""

from __future__ import annotations

from typing import Tuple

import torch
import torch.nn.functional as F


def signed_log(x: torch.Tensor, eps: float = 1e-12) -> torch.Tensor:
    """g(x) = sgn(x) * log(|x|).

    Used in the masked-autoencoder loss. Applying this transform places very
    small and very large positions on comparable scales so the regression
    does not collapse to fitting the largest positions.
    """
    return torch.sign(x) * torch.log(x.abs().clamp_min(eps))


def mae_loss(
    predicted_g_w: torch.Tensor,
    target_w: torch.Tensor,
) -> torch.Tensor:
    """MAE reconstruction loss on masked edges.

        L_AE = sum_{(i,a) in V_masked} ( g(w_ia) - g(w_hat_ia) )^2

    The head directly predicts g(w_hat) so only the targets are passed
    through the signed-log transform here.
    """
    target_g = signed_log(target_w)
    return F.mse_loss(predicted_g_w, target_g, reduction="mean")


def trade_prediction_loss(
    c_hat: torch.Tensor,      # (E,) classifier logits
    m_hat: torch.Tensor,      # (E,) regression magnitudes
    y: torch.Tensor,          # (E,) targets y_ia,t+1
    class_weight_pos: float = 1.0,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Hurdle loss (equation A.4).

        L_TP = sum BCE(c_hat, 1[y != 0])  +  sum_{y != 0} (y - m_hat)^2

    The returned tuple is (total_loss, bce_component, mse_component) to
    facilitate monitoring the two margins separately during training.
    """
    traded = (y != 0).float()
    # BCE over all edges (extensive margin).
    bce = F.binary_cross_entropy_with_logits(
        c_hat,
        traded,
        pos_weight=torch.tensor(class_weight_pos, device=c_hat.device, dtype=c_hat.dtype),
        reduction="mean",
    )
    # MSE only on the traded (y != 0) subset (intensive margin).
    mask = traded > 0
    if mask.any():
        mse = F.mse_loss(m_hat[mask], y[mask], reduction="mean")
    else:
        mse = m_hat.new_zeros(())
    return bce + mse, bce.detach(), mse.detach()
