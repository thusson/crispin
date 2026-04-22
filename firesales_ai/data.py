"""Data scaffolding for holdings graphs.

Data are expected as one `HoldingsSnapshot` per quarter t. A snapshot carries:

    - Investor node features (numerical + categorical).
    - Asset node features (numerical + categorical).
    - The edge list at t: investor_idx, asset_idx, market-value w, notional q.
    - The aggregate state zeta_{t+1} (e.g., the FSI reading at t+1).
    - The trade targets y_ia,t+1 for each edge (defined only on continuing
      positions with q_ia,t > 0; this is already enforced by the edge set).

The `HoldingsDataset` wraps a sequence of snapshots and produces
`GraphBatch` objects ready to feed to `GraphTransformer`.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence

import torch
from torch.utils.data import Dataset

from firesales_ai.config import FeatureSchema
from firesales_ai.model import GraphBatch


@dataclass
class HoldingsSnapshot:
    """One quarter's holdings graph plus next-quarter trade targets.

    Indices `investor_idx` and `asset_idx` must be local to this snapshot
    (i.e., contiguous integers starting from 0). The model is fully
    inductive so new investors / assets are fine between snapshots.

    Arrays are numpy or torch tensors; floats are float32, ints are int64.

    Attributes:
        investor_numerical: (I, F_inv_num) numerical investor features.
        investor_categorical: dict col_name -> (I,) int64 categorical codes.
        asset_numerical: (N, F_ast_num) numerical asset features.
        asset_categorical: dict col_name -> (N,) int64 categorical codes.
        investor_idx: (E,) int64 investor-local indices for each edge.
        asset_idx:    (E,) int64 asset-local indices for each edge.
        edge_market_value: (E,) float32 w_ia,t > 0 (US dollar value).
        edge_notional: (E,) float32 q_ia,t > 0 (shares / par value).
        aggregate_state: (K,) float32 aggregate state zeta_{t+1}.
        edge_target: Optional (E,) float32 of y_ia,t+1; None at inference.
    """

    investor_numerical: torch.Tensor
    investor_categorical: Dict[str, torch.Tensor]
    asset_numerical: torch.Tensor
    asset_categorical: Dict[str, torch.Tensor]
    investor_idx: torch.Tensor
    asset_idx: torch.Tensor
    edge_market_value: torch.Tensor
    edge_notional: torch.Tensor
    aggregate_state: torch.Tensor
    edge_target: Optional[torch.Tensor] = None

    @property
    def num_investors(self) -> int:
        return int(self.investor_numerical.shape[0])

    @property
    def num_assets(self) -> int:
        return int(self.asset_numerical.shape[0])

    @property
    def num_edges(self) -> int:
        return int(self.investor_idx.shape[0])

    def to_batch(self) -> GraphBatch:
        """Convert to the `GraphBatch` dataclass consumed by the model."""
        edge_index = torch.stack([self.investor_idx, self.asset_idx], dim=0).long()
        return GraphBatch(
            num_investors=self.num_investors,
            num_assets=self.num_assets,
            investor_numerical=self.investor_numerical.float(),
            investor_categorical={
                k: v.long() for k, v in self.investor_categorical.items()
            },
            asset_numerical=self.asset_numerical.float(),
            asset_categorical={
                k: v.long() for k, v in self.asset_categorical.items()
            },
            edge_index=edge_index,
            edge_market_value=self.edge_market_value.float(),
            edge_notional=self.edge_notional.float(),
            aggregate_state=self.aggregate_state.float(),
        )


class HoldingsDataset(Dataset):
    """A sequence of quarterly `HoldingsSnapshot` objects.

    For this problem the standard PyTorch DataLoader batching is not
    appropriate: each snapshot is its own graph and should be passed to the
    model as a single unit. We therefore use batch_size=1 in the DataLoader
    and return a `HoldingsSnapshot` directly.
    """

    def __init__(self, snapshots: Sequence[HoldingsSnapshot]) -> None:
        self.snapshots = list(snapshots)

    def __len__(self) -> int:
        return len(self.snapshots)

    def __getitem__(self, idx: int) -> HoldingsSnapshot:
        return self.snapshots[idx]


def collate_snapshot(batch: List[HoldingsSnapshot]) -> HoldingsSnapshot:
    """Identity collate: each DataLoader batch holds exactly one snapshot."""
    if len(batch) != 1:
        raise ValueError(
            "HoldingsDataset must be used with batch_size=1: each quarter is "
            "one graph and training proceeds one quarter at a time."
        )
    return batch[0]


# ----------------------------------------------------------------------
# Feature standardisation helpers
# ----------------------------------------------------------------------


@dataclass
class NumericalScaler:
    """Simple z-score scaler for numerical features.

    Fit on the training snapshots only; reuse the fitted means/stds for
    validation and test quarters so the transformation is identical across
    evaluation windows.
    """

    mean: torch.Tensor
    std: torch.Tensor

    @classmethod
    def fit(cls, columns: torch.Tensor) -> "NumericalScaler":
        mean = columns.mean(dim=0)
        std = columns.std(dim=0).clamp_min(1e-6)
        return cls(mean=mean, std=std)

    def transform(self, columns: torch.Tensor) -> torch.Tensor:
        return (columns - self.mean) / self.std


def build_schema(
    numerical: Sequence[str],
    categorical: Dict[str, int],
) -> FeatureSchema:
    """Shortcut to construct a `FeatureSchema`."""
    return FeatureSchema(
        numerical=list(numerical),
        categorical=dict(categorical),
    )
