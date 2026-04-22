"""The full graph-transformer backbone.

Composition:

    phi        : x_v -> h_v^(0)                    (feature embedding)
    L layers   : h_v^(l-1) -> h_v^(l)              (attention message passing)
    rho        : h_v^(L)   -> e_v in R^{d_e}       (readout)

All parameters are shared across node types (investors and assets are treated
as a single pool during message passing), which is what makes the architecture
inductive. Node-type information is injected through the initial features
`phi(x_v)`, which is different for the two types (different feature schemas).
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Dict, Optional

import torch
from torch import nn

from firesales_ai.config import ModelConfig
from firesales_ai.features import NodeFeatureEmbedding
from firesales_ai.message_passing import MessagePassingLayer
from firesales_ai.scatter import scatter_sum


@dataclass
class GraphBatch:
    """One quarter's bipartite holdings graph, packed for the model.

    Attributes:
        num_investors: I_t, number of investor nodes.
        num_assets:    N_t, number of asset nodes.
        investor_numerical: (I_t, F_num_inv) float tensor.
        investor_categorical: dict of (I_t,) long tensors.
        asset_numerical:    (N_t, F_num_ast) float tensor.
        asset_categorical:  dict of (N_t,) long tensors.
        edge_index:   (2, E) long tensor [investor_local_idx, asset_local_idx].
        edge_market_value: (E,) float tensor of w_ia,t > 0.
        edge_notional: (E,) float tensor of q_ia,t > 0.
        aggregate_state: (aggregate_state_dim,) float tensor zeta_{t+1}.
    """

    num_investors: int
    num_assets: int
    investor_numerical: torch.Tensor
    investor_categorical: Dict[str, torch.Tensor]
    asset_numerical: torch.Tensor
    asset_categorical: Dict[str, torch.Tensor]
    edge_index: torch.Tensor
    edge_market_value: torch.Tensor
    edge_notional: torch.Tensor
    aggregate_state: torch.Tensor

    @property
    def num_nodes(self) -> int:
        return self.num_investors + self.num_assets

    @property
    def num_edges(self) -> int:
        return self.edge_index.shape[1]

    def to(self, device: torch.device) -> "GraphBatch":
        move = lambda t: t.to(device) if isinstance(t, torch.Tensor) else t
        return GraphBatch(
            num_investors=self.num_investors,
            num_assets=self.num_assets,
            investor_numerical=move(self.investor_numerical),
            investor_categorical={k: move(v) for k, v in self.investor_categorical.items()},
            asset_numerical=move(self.asset_numerical),
            asset_categorical={k: move(v) for k, v in self.asset_categorical.items()},
            edge_index=move(self.edge_index),
            edge_market_value=move(self.edge_market_value),
            edge_notional=move(self.edge_notional),
            aggregate_state=move(self.aggregate_state),
        )


class GraphTransformer(nn.Module):
    """Backbone: feature embedding -> L message-passing layers -> readout."""

    def __init__(self, cfg: ModelConfig) -> None:
        super().__init__()
        self.cfg = cfg

        self.investor_embedding = NodeFeatureEmbedding(
            cfg.investor_features, cfg.d_h, cfg.d_c, cfg.dropout
        )
        self.asset_embedding = NodeFeatureEmbedding(
            cfg.asset_features, cfg.d_h, cfg.d_c, cfg.dropout
        )

        self.layers = nn.ModuleList(
            [
                MessagePassingLayer(cfg.d_h, cfg.num_heads, cfg.dropout)
                for _ in range(cfg.num_layers)
            ]
        )

        # Readout rho: R^{d_h} -> R^{d_e}. A single linear projection is
        # sufficient (Section 3, "After L rounds ... a readout layer rho
        # produces final asset and investor embeddings").
        self.readout = nn.Linear(cfg.d_h, cfg.d_e)

    # ------------------------------------------------------------------
    # Helpers
    # ------------------------------------------------------------------

    @staticmethod
    def _build_directed_edges(
        edge_index: torch.Tensor,
        num_investors: int,
        edge_market_value: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Materialise a symmetric directed edge list over the unified node pool.

        Investor local indices map to [0, num_investors); asset local indices
        are shifted by num_investors so that all nodes live in one index space.

        For each undirected edge (i, a) we emit two directed edges:
            - (a -> i): asset is the neighbour (src), investor is the query (dst)
            - (i -> a): investor is the neighbour (src), asset is the query (dst)

        The normalised edge exposure w_tilde is computed separately per
        destination-node neighbourhood so that each softmax (equation A.2)
        is over its own neighbourhood (equation 6).
        """
        inv_idx = edge_index[0]
        ast_idx = edge_index[1] + num_investors

        # a -> i: dst = investor, src = asset. Neighbourhood of investor i is
        # all its assets; normalise w by sum over a of w_ia.
        w_norm_i = _neighbourhood_normalise(edge_market_value, inv_idx)
        edges_a_to_i = torch.stack([ast_idx, inv_idx], dim=0)  # (2, E)

        # i -> a: dst = asset, src = investor. Normalise over investors
        # holding asset a.
        w_norm_a = _neighbourhood_normalise(edge_market_value, ast_idx)
        edges_i_to_a = torch.stack([inv_idx, ast_idx], dim=0)  # (2, E)

        directed = torch.cat([edges_a_to_i, edges_i_to_a], dim=1)       # (2, 2E)
        log_w = torch.log(torch.cat([w_norm_i, w_norm_a], dim=0).clamp_min(1e-20))
        return directed, log_w

    # ------------------------------------------------------------------
    # Forward
    # ------------------------------------------------------------------

    def forward(self, batch: GraphBatch) -> Dict[str, torch.Tensor]:
        """Compute final embeddings for every investor and asset node.

        Returns a dict with keys:
            investor_embeddings: (I_t, d_e)
            asset_embeddings:    (N_t, d_e)
            investor_hidden:     (I_t, d_h)  -- h^(L) before readout
            asset_hidden:        (N_t, d_h)
        """
        h_inv = self.investor_embedding(
            batch.investor_numerical, batch.investor_categorical
        )
        h_ast = self.asset_embedding(
            batch.asset_numerical, batch.asset_categorical
        )
        h = torch.cat([h_inv, h_ast], dim=0)                     # (I+N, d_h)

        directed_edges, edge_log_weight = self._build_directed_edges(
            batch.edge_index, batch.num_investors, batch.edge_market_value
        )

        for layer in self.layers:
            h = layer(h, directed_edges, edge_log_weight)

        h_inv_final = h[: batch.num_investors]
        h_ast_final = h[batch.num_investors :]

        return {
            "investor_hidden": h_inv_final,
            "asset_hidden": h_ast_final,
            "investor_embeddings": self.readout(h_inv_final),
            "asset_embeddings": self.readout(h_ast_final),
        }


def _neighbourhood_normalise(
    edge_value: torch.Tensor, dst_idx: torch.Tensor
) -> torch.Tensor:
    """Return w_tilde_vu = w_vu / sum_{k in N(v)} w_vk for each edge (equation 6).

    `dst_idx` gives the destination node (v) of each edge; the normalisation
    is performed per destination-node neighbourhood.
    """
    num_nodes = int(dst_idx.max().item()) + 1 if dst_idx.numel() > 0 else 0
    denom = scatter_sum(edge_value, dst_idx, num_nodes)
    return edge_value / (denom[dst_idx] + 1e-20)
