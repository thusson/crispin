"""Split conformal prediction intervals (Section 4.7).

Given calibration residuals s_ia = |y_ia - y_hat_ia|, the split conformal
interval at miscoverage level alpha is

    C_{1-alpha}(x) = [y_hat(x) - q_{1-alpha}, y_hat(x) + q_{1-alpha}],

where q_{1-alpha} is the ceil((n+1)(1-alpha)) / n quantile of the
calibration residuals (Angelopoulos & Bates, 2023).

We implement the three variants reported in the paper:

    - `StaticSplitConformal`: one fixed calibration set.
    - `LocallyAdaptiveConformal`: residuals normalised by the local median
      absolute deviation within deciles of |y_hat|.
    - `RollingWindowConformal`: recalibrates on the most recent `window`
      quarters before each evaluation quarter.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import List, Sequence

import math
import torch


def _conformal_quantile(scores: torch.Tensor, alpha: float) -> float:
    """The ceil((n+1)(1-alpha)) / n empirical quantile of `scores`."""
    n = scores.numel()
    if n == 0:
        return float("nan")
    level = math.ceil((n + 1) * (1.0 - alpha)) / n
    level = min(max(level, 0.0), 1.0)
    return float(torch.quantile(scores.float(), level))


@dataclass
class StaticSplitConformal:
    """Calibrate once on a fixed set of residuals."""

    residuals: torch.Tensor  # (n,) absolute residuals from calibration set

    def interval(self, y_hat: torch.Tensor, alpha: float) -> torch.Tensor:
        q = _conformal_quantile(self.residuals, alpha)
        low = y_hat - q
        high = y_hat + q
        return torch.stack([low, high], dim=-1)


@dataclass
class LocallyAdaptiveConformal:
    """Heteroscedastic intervals via residual normalisation within deciles of |y_hat|.

    The calibration step computes, for each decile of |y_hat|, the median
    absolute residual (MAD). Nonconformity scores are the absolute residual
    divided by that decile's MAD. At prediction time, the interval width at
    a query point scales with the MAD of the decile its |y_hat| falls into.
    """

    decile_edges: torch.Tensor   # (9,) boundaries defining deciles of |y_hat|
    decile_mad: torch.Tensor     # (10,) median absolute residual per decile
    norm_scores: torch.Tensor    # (n,) normalised calibration residuals

    @classmethod
    def fit(
        cls,
        y_hat_cal: torch.Tensor,
        y_cal: torch.Tensor,
    ) -> "LocallyAdaptiveConformal":
        abs_pred = y_hat_cal.abs().float()
        residuals = (y_cal - y_hat_cal).abs().float()

        edges = torch.quantile(
            abs_pred, torch.linspace(0.1, 0.9, 9, dtype=torch.float32)
        )
        decile = torch.bucketize(abs_pred, edges)   # 0..10 (torch is inclusive on right)
        decile = decile.clamp(max=9)                # ensure 0..9

        mad = torch.zeros(10)
        for d in range(10):
            mask = decile == d
            if mask.any():
                mad[d] = residuals[mask].median()
            else:
                mad[d] = residuals.median()
        mad = mad.clamp_min(1e-6)

        norm_scores = residuals / mad[decile]
        return cls(decile_edges=edges, decile_mad=mad, norm_scores=norm_scores)

    def interval(self, y_hat: torch.Tensor, alpha: float) -> torch.Tensor:
        q = _conformal_quantile(self.norm_scores, alpha)
        abs_pred = y_hat.abs().float()
        decile = torch.bucketize(abs_pred, self.decile_edges).clamp(max=9)
        width = q * self.decile_mad[decile]
        return torch.stack([y_hat - width, y_hat + width], dim=-1)


class RollingWindowConformal:
    """Maintain a rolling calibration window across quarters."""

    def __init__(self, window: int = 8) -> None:
        self.window = window
        self._residual_history: List[torch.Tensor] = []

    def update(self, residuals: torch.Tensor) -> None:
        self._residual_history.append(residuals.detach().cpu())
        if len(self._residual_history) > self.window:
            self._residual_history.pop(0)

    def interval(self, y_hat: torch.Tensor, alpha: float) -> torch.Tensor:
        if not self._residual_history:
            raise RuntimeError("No calibration residuals accumulated yet.")
        pool = torch.cat(self._residual_history)
        q = _conformal_quantile(pool, alpha)
        return torch.stack([y_hat - q, y_hat + q], dim=-1)
