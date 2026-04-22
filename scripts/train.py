"""End-to-end training script.

Expected data layout: a Python file that, when imported, exposes two
iterables `train_snapshots` and `val_snapshots` of `HoldingsSnapshot`
objects, plus `investor_schema` and `asset_schema` `FeatureSchema`s.

Typical usage:

    python scripts/train.py --data-module my_data --checkpoint-dir ./ckpt

Users wire their own data loading by writing the import module that
produces the snapshots. See `firesales_ai.data.HoldingsSnapshot` for the
expected fields.
"""

from __future__ import annotations

import argparse
import importlib
import sys
from pathlib import Path

import torch

# Make the project root importable when running this script directly.
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from firesales_ai.config import ModelConfig, TrainConfig  # noqa: E402
from firesales_ai.train import (  # noqa: E402
    build_model,
    evaluate_supervised,
    finetune_supervised,
    pretrain_mae,
)


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Train the fire-sales GNN.")
    p.add_argument(
        "--data-module",
        required=True,
        help=(
            "Python module path exposing train_snapshots, val_snapshots, "
            "investor_schema and asset_schema attributes."
        ),
    )
    p.add_argument("--checkpoint-dir", default="checkpoints")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--skip-mae", action="store_true", help="Skip MAE pretraining.")
    p.add_argument("--device", default="cuda")
    p.add_argument(
        "--no-amp",
        action="store_true",
        help="Disable mixed precision (use full FP32).",
    )
    return p.parse_args()


def main() -> None:
    args = parse_args()
    data = importlib.import_module(args.data_module)
    train_snapshots = data.train_snapshots
    val_snapshots = data.val_snapshots
    investor_schema = data.investor_schema
    asset_schema = data.asset_schema
    aggregate_state_dim = getattr(data, "aggregate_state_dim", 1)

    model_cfg = ModelConfig(
        investor_features=investor_schema,
        asset_features=asset_schema,
        aggregate_state_dim=aggregate_state_dim,
    )
    train_cfg = TrainConfig(
        checkpoint_dir=args.checkpoint_dir,
        device=args.device,
        seed=args.seed,
        amp=not args.no_amp,
    )

    torch.manual_seed(train_cfg.seed)

    state = build_model(model_cfg)
    num_params = sum(p.numel() for p in state.parameters())
    print(f"Model parameters: {num_params / 1e6:.2f}M")

    if not args.skip_mae:
        print("== Phase 1: MAE pretraining ==")
        pretrain_mae(state, train_snapshots, val_snapshots, train_cfg)

    print("== Phase 2: supervised fine-tuning ==")
    best_metrics = finetune_supervised(
        state, train_snapshots, val_snapshots, train_cfg
    )
    print("Best validation metrics:", best_metrics)

    print("== Final evaluation ==")
    final_metrics = evaluate_supervised(state, val_snapshots, train_cfg)
    print("Final validation metrics:", final_metrics)


if __name__ == "__main__":
    main()
