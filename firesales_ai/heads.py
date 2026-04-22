"""Prediction heads for the two training phases.

- `MAEHead` reconstructs masked position sizes (Appendix B "Loss Functions").
  It takes the final investor and asset embeddings for each masked edge and
  predicts g(w_ia) where g(x) = sgn(x) * log(|x|).

- `TradePredictionHead` is the hurdle model of equation (9):

        y_hat_ia = sigma(c_hat_ia) * m_hat_ia

  It takes (e_i, e_a, zeta) and branches into a classification logit and a
  regression magnitude. Training uses BCE for the classifier and MSE for the
  regressor restricted to the y != 0 subset (equation A.4).
"""

from __future__ import annotations

from typing import Tuple

import torch
from torch import nn


class _FeedForward(nn.Sequential):
    def __init__(self, in_dim: int, hidden_dim: int, out_dim: int, dropout: float) -> None:
        super().__init__(
            nn.Linear(in_dim, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, out_dim),
        )


class MAEHead(nn.Module):
    """Masked-autoencoder head: predicts g(w_ia) for masked edges."""

    def __init__(self, d_e: int, hidden_dim: int, dropout: float) -> None:
        super().__init__()
        self.net = _FeedForward(2 * d_e, hidden_dim, 1, dropout)

    def forward(
        self,
        investor_emb: torch.Tensor,   # (E_masked, d_e)
        asset_emb: torch.Tensor,      # (E_masked, d_e)
    ) -> torch.Tensor:
        """Return predicted g(w_ia) for each masked edge, shape (E_masked,)."""
        x = torch.cat([investor_emb, asset_emb], dim=-1)
        return self.net(x).squeeze(-1)


class TradePredictionHead(nn.Module):
    """Hurdle head: (e_i, e_a, zeta) -> (classification logit, regression value)."""

    def __init__(
        self,
        d_e: int,
        aggregate_state_dim: int,
        hidden_dim: int,
        dropout: float,
    ) -> None:
        super().__init__()
        in_dim = 2 * d_e + aggregate_state_dim
        # Shared trunk plus two heads (one scalar each). Keeping a shared trunk
        # allows the classifier and regressor to reuse intermediate features
        # while remaining separate hurdle components.
        self.trunk = nn.Sequential(
            nn.Linear(in_dim, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
        )
        self.classifier = nn.Linear(hidden_dim, 1)   # c_hat
        self.regressor = nn.Linear(hidden_dim, 1)    # m_hat

    def forward(
        self,
        investor_emb: torch.Tensor,       # (E, d_e)
        asset_emb: torch.Tensor,          # (E, d_e)
        aggregate_state: torch.Tensor,    # (aggregate_state_dim,) or (E, aggregate_state_dim)
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Return (c_hat, m_hat); each of shape (E,)."""
        if aggregate_state.dim() == 1:
            aggregate_state = aggregate_state.unsqueeze(0).expand(
                investor_emb.shape[0], -1
            )
        x = torch.cat([investor_emb, asset_emb, aggregate_state], dim=-1)
        z = self.trunk(x)
        c_hat = self.classifier(z).squeeze(-1)
        m_hat = self.regressor(z).squeeze(-1)
        return c_hat, m_hat

    @staticmethod
    def combine(c_hat: torch.Tensor, m_hat: torch.Tensor) -> torch.Tensor:
        """Combined hurdle prediction y_hat = sigma(c_hat) * m_hat (equation 9)."""
        return torch.sigmoid(c_hat) * m_hat
