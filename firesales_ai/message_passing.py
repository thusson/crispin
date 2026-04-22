"""A single message-passing layer of the graph transformer.

Each layer l computes, for every node v:

    M_v^(l)   = M^(l) ( h_v^(l-1) )               (equation 5)
    m_v^(l)   = MultiHeadAttention( h^(l-1), M^(l), edges, log w_tilde )
                                                   (equations A.1-A.3)
    h_v^(l)   = U^(l) ( h_v^(l-1),  m_v^(l) )     (equation 7)

M^(l) and U^(l) are parameterised as small feed-forward networks with GELU
non-linearities (footnote 1 of Appendix B).
"""

from __future__ import annotations

import torch
from torch import nn

from firesales_ai.attention import MultiHeadGraphAttention


def _feed_forward(in_dim: int, out_dim: int, dropout: float) -> nn.Sequential:
    """Single-hidden-layer feed-forward with GELU, used for M^(l) and U^(l).

    Kept parameter-light (no expansion layer) so the whole backbone stays
    close to the ~1.3M figure reported in Section 4.1.
    """
    return nn.Sequential(
        nn.Linear(in_dim, out_dim),
        nn.GELU(),
        nn.Dropout(dropout),
    )


class MessagePassingLayer(nn.Module):
    """One layer of attention-based message passing with residual+LayerNorm.

    The residual connection and LayerNorm around the update are standard
    practice for transformer-style architectures and are needed to train
    deep GNNs stably; they are consistent with the paper's description of
    U^(l) as a feed-forward network.
    """

    def __init__(self, d_h: int, num_heads: int, dropout: float) -> None:
        super().__init__()
        self.message_fn = _feed_forward(d_h, d_h, dropout)
        self.attention = MultiHeadGraphAttention(d_h, num_heads, dropout)
        # U^(l): R^{2 d_h} -> R^{d_h}, fed (h^(l-1), m^(l)) concatenated.
        self.update_fn = _feed_forward(2 * d_h, d_h, dropout)
        self.norm = nn.LayerNorm(d_h)
        self.dropout = nn.Dropout(dropout)

    def forward(
        self,
        h: torch.Tensor,
        edge_index: torch.Tensor,
        edge_log_weight: torch.Tensor,
    ) -> torch.Tensor:
        messages = self.message_fn(h)                                  # (N, d_h)
        aggregated = self.attention(h, messages, edge_index, edge_log_weight)
        update_input = torch.cat([h, aggregated], dim=-1)              # (N, 2 d_h)
        delta = self.update_fn(update_input)
        # Residual connection keeps the identity path for stable training.
        return self.norm(h + self.dropout(delta))
