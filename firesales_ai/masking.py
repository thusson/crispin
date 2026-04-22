"""Edge-masking utilities for the masked-autoencoder pretraining phase.

During MAE pretraining a fraction `mask_rate` of edges is randomly hidden
from message passing. The model computes embeddings on the remaining
(visible) graph and then must reconstruct the market-value size of the
hidden edges using only its investor and asset embeddings. This forces the
representations to encode co-holding structure.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch

from firesales_ai.data import HoldingsSnapshot


@dataclass
class MaskedSnapshot:
    """Snapshot with masked edges removed, plus the masked edge info.

    `visible` is a new `HoldingsSnapshot` that can be fed to the model;
    `masked_*` tensors hold the hidden edges so the MAE head can score them.
    """

    visible: HoldingsSnapshot
    masked_investor_idx: torch.Tensor
    masked_asset_idx: torch.Tensor
    masked_market_value: torch.Tensor


def mask_edges(
    snap: HoldingsSnapshot,
    mask_rate: float,
    generator: torch.Generator | None = None,
) -> MaskedSnapshot:
    """Remove a random fraction of edges from a snapshot.

    Node features are passed through unchanged. Only the edge list is
    split into a visible and a masked subset.
    """
    if not 0.0 <= mask_rate < 1.0:
        raise ValueError("mask_rate must be in [0, 1).")

    num_edges = snap.num_edges
    num_masked = int(round(num_edges * mask_rate))
    if num_masked == 0:
        empty_i = snap.investor_idx[:0].clone()
        empty_a = snap.asset_idx[:0].clone()
        empty_w = snap.edge_market_value[:0].clone()
        return MaskedSnapshot(snap, empty_i, empty_a, empty_w)

    perm = torch.randperm(num_edges, generator=generator)
    masked_idx = perm[:num_masked]
    visible_idx = perm[num_masked:]

    visible = HoldingsSnapshot(
        investor_numerical=snap.investor_numerical,
        investor_categorical=snap.investor_categorical,
        asset_numerical=snap.asset_numerical,
        asset_categorical=snap.asset_categorical,
        investor_idx=snap.investor_idx[visible_idx],
        asset_idx=snap.asset_idx[visible_idx],
        edge_market_value=snap.edge_market_value[visible_idx],
        edge_notional=snap.edge_notional[visible_idx],
        aggregate_state=snap.aggregate_state,
        edge_target=None,           # irrelevant during MAE pretraining
    )
    return MaskedSnapshot(
        visible=visible,
        masked_investor_idx=snap.investor_idx[masked_idx],
        masked_asset_idx=snap.asset_idx[masked_idx],
        masked_market_value=snap.edge_market_value[masked_idx],
    )
