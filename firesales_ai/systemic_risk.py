"""Investor-level selling intensity (equation 12 and Section 4.4).

For each investor i at quarter t+1, the realised selling intensity is

    S_{i,t+1} = (1 / AUM_{i,t}) * sum_a w_{ia,t} * max(-(q_{ia,t+1} - q_{ia,t}) / q_{ia,t}, 0)

The GNN-predicted counterpart replaces the realised fractional quantity
change by the model's predicted y_hat_{ia,t+1}:

    S_hat_{i,t+1} = (1 / AUM_{i,t}) * sum_a w_{ia,t} * max(-y_hat_{ia,t+1}, 0)
"""

from __future__ import annotations

import torch

from firesales_ai.scatter import scatter_sum


def predicted_selling_intensity(
    investor_idx: torch.Tensor,    # (E,) investor-local index per edge
    edge_market_value: torch.Tensor,  # (E,) w_{ia,t}
    y_hat: torch.Tensor,           # (E,) predicted y = log(q_{t+1}/q_t)
    num_investors: int,
    aum: torch.Tensor | None = None,  # (I,) investor AUM at t; defaults to sum_w
) -> torch.Tensor:
    """Compute S_hat_i for every investor in the snapshot."""
    neg_y = (-y_hat).clamp(min=0.0)
    dollar_sells = edge_market_value * neg_y
    summed = scatter_sum(dollar_sells, investor_idx.long(), num_investors)
    if aum is None:
        aum = scatter_sum(edge_market_value, investor_idx.long(), num_investors)
    return summed / aum.clamp_min(1e-12)


def realised_selling_intensity(
    investor_idx: torch.Tensor,
    edge_market_value: torch.Tensor,
    q_t: torch.Tensor,            # (E,) q_{ia,t}
    q_tp1: torch.Tensor,          # (E,) q_{ia,t+1}
    num_investors: int,
    aum: torch.Tensor | None = None,
) -> torch.Tensor:
    """Compute S_i using realised next-quarter notional quantities."""
    frac = (q_tp1 - q_t) / q_t.clamp_min(1e-12)
    neg_frac = (-frac).clamp(min=0.0)
    dollar_sells = edge_market_value * neg_frac
    summed = scatter_sum(dollar_sells, investor_idx.long(), num_investors)
    if aum is None:
        aum = scatter_sum(edge_market_value, investor_idx.long(), num_investors)
    return summed / aum.clamp_min(1e-12)
