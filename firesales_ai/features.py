"""Input feature embedding (phi).

For each node v, the characteristics vector x_v is constructed by concatenating
learned embeddings for categorical columns with the raw numerical columns; the
concatenation is then mapped to a d_h-dimensional hidden state via a small
feed-forward network. GELU non-linearities are used throughout (Appendix B).
"""

from __future__ import annotations

from typing import Dict

import torch
from torch import nn

from firesales_ai.config import FeatureSchema


class NodeFeatureEmbedding(nn.Module):
    """Implements phi: x_v -> h_v^(0) in R^{d_h}.

    Categorical features are passed through per-column embedding tables of
    dimension d_c. Their outputs are concatenated with the numerical feature
    vector and projected through a two-layer MLP with GELU non-linearities to
    the hidden dimension d_h.
    """

    def __init__(
        self,
        schema: FeatureSchema,
        d_h: int,
        d_c: int,
        dropout: float,
    ) -> None:
        super().__init__()
        self.schema = schema
        self.d_h = d_h
        self.d_c = d_c

        self.cat_embeddings = nn.ModuleDict(
            {
                name: nn.Embedding(cardinality, d_c)
                for name, cardinality in schema.categorical.items()
            }
        )
        raw_dim = schema.raw_dim(d_c)
        # phi is parameterised as a feed-forward network (Figure 1 caption).
        self.mlp = nn.Sequential(
            nn.Linear(max(raw_dim, 1), d_h),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_h, d_h),
        )

    def forward(
        self,
        numerical: torch.Tensor,
        categorical: Dict[str, torch.Tensor],
    ) -> torch.Tensor:
        """Compute initial node embeddings.

        Args:
            numerical: (N, num_numerical) float tensor.
            categorical: dict mapping column name -> (N,) long tensor.

        Returns:
            (N, d_h) float tensor of initial embeddings.
        """
        parts = []
        if self.schema.num_numerical > 0:
            parts.append(numerical)
        for name in self.schema.categorical:
            parts.append(self.cat_embeddings[name](categorical[name]))
        if not parts:
            # No features -> learnable bias only.
            x = numerical.new_zeros(numerical.shape[0], 1)
        else:
            x = torch.cat(parts, dim=-1)
        return self.mlp(x)
