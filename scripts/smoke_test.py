"""Synthetic-data smoke test for the fire-sales GNN pipeline.

Generates a few tiny quarters of fake holdings data, builds the model,
runs a couple of MAE pretraining epochs and a couple of supervised
epochs, and prints the final metrics. Intended as a quick "does
everything wire together" check; not a correctness test of the model.
"""

from __future__ import annotations

import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from firesales_ai.config import ModelConfig, TrainConfig  # noqa: E402
from firesales_ai.data import HoldingsSnapshot, build_schema  # noqa: E402
from firesales_ai.train import (  # noqa: E402
    build_model,
    evaluate_supervised,
    finetune_supervised,
    pretrain_mae,
)


def _make_snapshot(seed: int, num_investors=30, num_assets=40, avg_deg=6) -> HoldingsSnapshot:
    g = torch.Generator().manual_seed(seed)
    num_edges = min(num_investors * num_assets, num_investors * avg_deg)

    investor_numerical = torch.randn(num_investors, 2, generator=g)
    investor_categorical = {
        "inst_type": torch.randint(0, 5, (num_investors,), generator=g),
    }
    asset_numerical = torch.randn(num_assets, 3, generator=g)
    asset_categorical = {
        "asset_class": torch.randint(0, 4, (num_assets,), generator=g),
    }

    # Random edges, deduplicated.
    investor_idx = torch.randint(0, num_investors, (num_edges,), generator=g)
    asset_idx = torch.randint(0, num_assets, (num_edges,), generator=g)
    pair = investor_idx * num_assets + asset_idx
    unique_pairs = torch.unique(pair)
    investor_idx = unique_pairs // num_assets
    asset_idx = unique_pairs % num_assets
    num_edges = investor_idx.shape[0]
    edge_market_value = torch.rand(num_edges, generator=g) * 1000 + 1.0
    edge_notional = torch.rand(num_edges, generator=g) * 500 + 1.0
    # A partially sparse target: 50% are zeros, rest ~ N(0, 0.5).
    signal = 0.3 * investor_numerical[investor_idx, 0] + 0.2 * asset_numerical[asset_idx, 1]
    zeros = (torch.rand(num_edges, generator=g) < 0.5).float()
    edge_target = (1 - zeros) * (signal + 0.4 * torch.randn(num_edges, generator=g))
    aggregate_state = torch.randn(1, generator=g) * 0.5

    return HoldingsSnapshot(
        investor_numerical=investor_numerical,
        investor_categorical=investor_categorical,
        asset_numerical=asset_numerical,
        asset_categorical=asset_categorical,
        investor_idx=investor_idx,
        asset_idx=asset_idx,
        edge_market_value=edge_market_value,
        edge_notional=edge_notional,
        aggregate_state=aggregate_state,
        edge_target=edge_target,
    )


def main() -> None:
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Using device: {device}")

    investor_schema = build_schema(
        numerical=["aum_log", "flow_lag"],
        categorical={"inst_type": 5},
    )
    asset_schema = build_schema(
        numerical=["amt_out_log", "num_holders_log", "coupon"],
        categorical={"asset_class": 4},
    )

    train_snapshots = [_make_snapshot(i) for i in range(3)]
    val_snapshots = [_make_snapshot(100 + i) for i in range(2)]

    model_cfg = ModelConfig(
        investor_features=investor_schema,
        asset_features=asset_schema,
        d_h=64, d_e=32, num_layers=2, num_heads=2, head_hidden=64, dropout=0.1,
    )
    train_cfg = TrainConfig(
        mae_epochs=2, supervised_epochs=3, early_stopping_patience=10,
        device=device, amp=(device == "cuda"),
    )

    state = build_model(model_cfg)
    num_params = sum(p.numel() for p in state.parameters())
    print(f"Model parameters: {num_params}")

    print("-- MAE pretraining --")
    pretrain_mae(state, train_snapshots, val_snapshots, train_cfg)

    print("-- Supervised fine-tune --")
    metrics = finetune_supervised(state, train_snapshots, val_snapshots, train_cfg)
    print("Best:", metrics)

    final = evaluate_supervised(state, val_snapshots, train_cfg)
    print("Final:", final)


if __name__ == "__main__":
    main()
