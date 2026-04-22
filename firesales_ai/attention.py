"""Multi-head bipartite graph attention with normalised-exposure log-bias.

Implements equations (A.1)-(A.3) of Appendix B of Clayton & Coppola (2026):

    Q_v^(l,s) = W_q^(l,s) h_v^(l-1)        in R^{d_k}
    K_u^(l,s) = W_k^(l,s) h_u^(l-1)        in R^{d_k}
    V_u^(l,s) = W_v^(l,s) M_u^(l)          in R^{d_v}

    alpha_vu^(l,s) = softmax_u( (Q_v . K_u) / sqrt(d_k)  +  log w_tilde_vu )

    m_v^(l,s)  = sum_{u in N(v)} alpha_vu^(l,s) V_u^(l,s)
    m_v^(l)    = aggregate_{s}( m_v^(l,s) )

where d_k = d_v = d_h / S_A. The per-head outputs are concatenated across heads
so that m_v^(l) is in R^{d_h}; this is the only reconciliation consistent with
the update function signature U^(l): R^{2 d_h} -> R^{d_h} in equation (7).

Parameters are fully shared across node types. Because the holdings graph is
bipartite, we feed the attention layer a directed edge list that contains each
investor-asset edge in both directions (investor->asset and asset->investor).
"""

from __future__ import annotations

import math

import torch
from torch import nn

from firesales_ai.scatter import scatter_softmax, scatter_sum


class MultiHeadGraphAttention(nn.Module):
    """One round of attention-weighted message aggregation."""

    def __init__(self, d_h: int, num_heads: int, dropout: float) -> None:
        super().__init__()
        if d_h % num_heads != 0:
            raise ValueError("d_h must be divisible by num_heads.")
        self.d_h = d_h
        self.num_heads = num_heads
        self.d_k = d_h // num_heads      # d_k = d_v = d_h / S_A

        self.W_q = nn.Linear(d_h, d_h, bias=False)
        self.W_k = nn.Linear(d_h, d_h, bias=False)
        self.W_v = nn.Linear(d_h, d_h, bias=False)
        self.attn_dropout = nn.Dropout(dropout)

    def forward(
        self,
        h: torch.Tensor,              # (N, d_h)   h^(l-1)
        messages: torch.Tensor,       # (N, d_h)   M^(l)(h^(l-1))
        edge_index: torch.Tensor,     # (2, E)     row 0 = src (neighbour u), row 1 = dst (query v)
        edge_log_weight: torch.Tensor,  # (E,)     log w_tilde_vu additive bias
    ) -> torch.Tensor:
        """Return aggregated messages m_v^(l) of shape (N, d_h)."""
        N = h.shape[0]
        H, d_k = self.num_heads, self.d_k

        q = self.W_q(h).view(N, H, d_k)
        k = self.W_k(h).view(N, H, d_k)
        v = self.W_v(messages).view(N, H, d_k)

        src, dst = edge_index[0], edge_index[1]

        q_dst = q.index_select(0, dst)          # (E, H, d_k)
        k_src = k.index_select(0, src)          # (E, H, d_k)
        v_src = v.index_select(0, src)          # (E, H, d_k)

        # Scaled dot-product logits plus log-exposure bias (equation A.2).
        logits = (q_dst * k_src).sum(dim=-1) / math.sqrt(d_k)   # (E, H)
        logits = logits + edge_log_weight.unsqueeze(-1)          # broadcast over heads

        # Neighbourhood softmax.
        alpha = scatter_softmax(logits, dst, num_segments=N)     # (E, H)
        alpha = self.attn_dropout(alpha)

        # Weighted aggregation of values per head.
        weighted = alpha.unsqueeze(-1) * v_src                   # (E, H, d_k)
        per_head = scatter_sum(weighted, dst, num_segments=N)    # (N, H, d_k)

        # Concatenate heads to return R^{d_h}.
        return per_head.reshape(N, H * d_k)
