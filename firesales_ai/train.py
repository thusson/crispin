"""Two-phase training procedure (Section 3, Appendix B).

Phase 1: self-supervised masked-autoencoder pretraining of the backbone.
Phase 2: supervised fine-tuning on the trade prediction hurdle objective.

Both phases use AdamW with learning rate 1e-3 and weight decay 1e-2, and
reduce the learning rate on a validation plateau. Phase 2 early-stops on
validation regression correlation (Appendix B footnote 7).
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

import torch
from torch import nn
from torch.optim import AdamW
from torch.optim.lr_scheduler import ReduceLROnPlateau

from firesales_ai.config import ModelConfig, TrainConfig
from firesales_ai.data import HoldingsSnapshot
from firesales_ai.heads import MAEHead, TradePredictionHead
from firesales_ai.losses import (
    mae_loss,
    signed_log,
    trade_prediction_loss,
)
from firesales_ai.masking import mask_edges
from firesales_ai.metrics import auc_roc, pearson_corr, r_squared
from firesales_ai.model import GraphTransformer


@dataclass
class TrainState:
    """Lightweight container for model + heads passed between phases."""

    backbone: GraphTransformer
    mae_head: MAEHead
    trade_head: TradePredictionHead

    def parameters(self) -> Iterable[nn.Parameter]:
        yield from self.backbone.parameters()
        yield from self.mae_head.parameters()
        yield from self.trade_head.parameters()

    def train(self) -> None:
        self.backbone.train()
        self.mae_head.train()
        self.trade_head.train()

    def eval(self) -> None:
        self.backbone.eval()
        self.mae_head.eval()
        self.trade_head.eval()

    def to(self, device: torch.device) -> "TrainState":
        self.backbone.to(device)
        self.mae_head.to(device)
        self.trade_head.to(device)
        return self


def build_model(model_cfg: ModelConfig) -> TrainState:
    """Instantiate the backbone and both prediction heads."""
    backbone = GraphTransformer(model_cfg)
    mae_head = MAEHead(model_cfg.d_e, model_cfg.head_hidden, model_cfg.dropout)
    trade_head = TradePredictionHead(
        model_cfg.d_e,
        model_cfg.aggregate_state_dim,
        model_cfg.head_hidden,
        model_cfg.dropout,
    )
    return TrainState(backbone, mae_head, trade_head)


# ----------------------------------------------------------------------
# Phase 1: MAE pretraining
# ----------------------------------------------------------------------


def pretrain_mae(
    state: TrainState,
    train_snapshots: Sequence[HoldingsSnapshot],
    val_snapshots: Sequence[HoldingsSnapshot],
    train_cfg: TrainConfig,
) -> None:
    """Train the GNN backbone + MAE head on the masked reconstruction task.

    Optimises parameters of `state.backbone` and `state.mae_head` jointly;
    the trade prediction head is untouched.
    """
    device = torch.device(train_cfg.device)
    state.to(device)
    torch.manual_seed(train_cfg.seed)
    rng = torch.Generator().manual_seed(train_cfg.seed)

    params = list(state.backbone.parameters()) + list(state.mae_head.parameters())
    optimizer = AdamW(
        params, lr=train_cfg.learning_rate, weight_decay=train_cfg.weight_decay
    )
    scheduler = ReduceLROnPlateau(
        optimizer,
        mode="min",
        factor=train_cfg.lr_plateau_factor,
        patience=train_cfg.lr_plateau_patience,
    )
    scaler = torch.amp.GradScaler("cuda", enabled=train_cfg.amp)

    for epoch in range(1, train_cfg.mae_epochs + 1):
        state.train()
        train_loss = 0.0
        train_count = 0
        for snap in train_snapshots:
            masked = mask_edges(snap, train_cfg.mae_mask_rate, generator=rng)
            batch = masked.visible.to_batch().to(device)
            m_inv = masked.masked_investor_idx.to(device)
            m_ast = masked.masked_asset_idx.to(device)
            m_w = masked.masked_market_value.to(device).float()

            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast(device_type="cuda", enabled=train_cfg.amp):
                out = state.backbone(batch)
                inv_e = out["investor_embeddings"][m_inv]
                ast_e = out["asset_embeddings"][m_ast]
                pred = state.mae_head(inv_e, ast_e)
                loss = mae_loss(pred, m_w)
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(params, 1.0)
            scaler.step(optimizer)
            scaler.update()

            train_loss += float(loss.detach()) * m_w.shape[0]
            train_count += m_w.shape[0]

        val_loss = _eval_mae(state, val_snapshots, train_cfg)
        if train_count > 0:
            train_loss /= train_count
        scheduler.step(val_loss)

        print(
            f"[MAE][Epoch {epoch:3d}/{train_cfg.mae_epochs}] "
            f"train_loss={train_loss:.4f}  val_loss={val_loss:.4f}  "
            f"lr={optimizer.param_groups[0]['lr']:.2e}"
        )

    _save_checkpoint(state, train_cfg, name="mae_backbone.pt")


@torch.no_grad()
def _eval_mae(
    state: TrainState,
    snapshots: Sequence[HoldingsSnapshot],
    train_cfg: TrainConfig,
) -> float:
    if not snapshots:
        return float("nan")
    device = torch.device(train_cfg.device)
    state.eval()
    total = 0.0
    count = 0
    rng = torch.Generator().manual_seed(train_cfg.seed + 1)
    for snap in snapshots:
        masked = mask_edges(snap, train_cfg.mae_mask_rate, generator=rng)
        batch = masked.visible.to_batch().to(device)
        m_inv = masked.masked_investor_idx.to(device)
        m_ast = masked.masked_asset_idx.to(device)
        m_w = masked.masked_market_value.to(device).float()
        out = state.backbone(batch)
        pred = state.mae_head(
            out["investor_embeddings"][m_inv],
            out["asset_embeddings"][m_ast],
        )
        loss = mae_loss(pred, m_w)
        total += float(loss) * m_w.shape[0]
        count += m_w.shape[0]
    return total / max(count, 1)


# ----------------------------------------------------------------------
# Phase 2: supervised fine-tuning on the hurdle objective
# ----------------------------------------------------------------------


def finetune_supervised(
    state: TrainState,
    train_snapshots: Sequence[HoldingsSnapshot],
    val_snapshots: Sequence[HoldingsSnapshot],
    train_cfg: TrainConfig,
) -> Dict[str, float]:
    """Fine-tune the backbone plus the trade prediction head.

    The MAE head is frozen for this phase (Section 3 "Training Strategy").
    Early stops on validation regression correlation with the specified
    patience; returns the best-epoch metrics.
    """
    device = torch.device(train_cfg.device)
    state.to(device)

    for p in state.mae_head.parameters():
        p.requires_grad_(False)

    params = [p for p in state.backbone.parameters()] + [
        p for p in state.trade_head.parameters()
    ]
    optimizer = AdamW(
        params, lr=train_cfg.learning_rate, weight_decay=train_cfg.weight_decay
    )
    scheduler = ReduceLROnPlateau(
        optimizer,
        mode="max",
        factor=train_cfg.lr_plateau_factor,
        patience=train_cfg.lr_plateau_patience,
    )
    scaler = torch.amp.GradScaler("cuda", enabled=train_cfg.amp)

    best_corr = -float("inf")
    best_metrics: Dict[str, float] = {}
    epochs_no_improve = 0

    for epoch in range(1, train_cfg.supervised_epochs + 1):
        state.backbone.train()
        state.trade_head.train()
        epoch_bce = 0.0
        epoch_mse = 0.0
        edges_seen = 0
        for snap in train_snapshots:
            batch, y = _prepare_supervised_batch(snap, train_cfg)
            batch = batch.to(device)
            y = y.to(device)

            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast(device_type="cuda", enabled=train_cfg.amp):
                out = state.backbone(batch)
                inv_e = out["investor_embeddings"][batch.edge_index[0]]
                ast_e = out["asset_embeddings"][batch.edge_index[1]]
                c_hat, m_hat = state.trade_head(inv_e, ast_e, batch.aggregate_state)
                loss, bce, mse = trade_prediction_loss(c_hat, m_hat, y)
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(params, 1.0)
            scaler.step(optimizer)
            scaler.update()

            epoch_bce += float(bce) * y.shape[0]
            epoch_mse += float(mse) * y.shape[0]
            edges_seen += y.shape[0]

        metrics = evaluate_supervised(state, val_snapshots, train_cfg)
        scheduler.step(metrics["reg_corr"])

        train_bce = epoch_bce / max(edges_seen, 1)
        train_mse = epoch_mse / max(edges_seen, 1)
        print(
            f"[TP ][Epoch {epoch:3d}/{train_cfg.supervised_epochs}] "
            f"train_bce={train_bce:.4f} train_mse={train_mse:.4f}  "
            f"val_auc={metrics['auc']:.4f} val_r2={metrics['r2']:.4f} "
            f"val_corr={metrics['reg_corr']:.4f}  "
            f"lr={optimizer.param_groups[0]['lr']:.2e}"
        )

        if metrics["reg_corr"] > best_corr + 1e-6:
            best_corr = metrics["reg_corr"]
            best_metrics = metrics
            epochs_no_improve = 0
            _save_checkpoint(state, train_cfg, name="best_supervised.pt")
        else:
            epochs_no_improve += 1
            if epochs_no_improve >= train_cfg.early_stopping_patience:
                print(
                    f"[TP ] Early stopping at epoch {epoch} "
                    f"(no improvement for {epochs_no_improve} epochs)."
                )
                break

    return best_metrics


def _prepare_supervised_batch(
    snap: HoldingsSnapshot,
    train_cfg: TrainConfig,
) -> Tuple["GraphBatch", torch.Tensor]:  # noqa: F821 (forward ref for readability)
    if snap.edge_target is None:
        raise ValueError("Supervised training requires edge_target on each snapshot.")
    batch = snap.to_batch()
    y = snap.edge_target.float().clamp(*train_cfg.target_clip)
    return batch, y


@torch.no_grad()
def evaluate_supervised(
    state: TrainState,
    snapshots: Sequence[HoldingsSnapshot],
    train_cfg: TrainConfig,
) -> Dict[str, float]:
    """Report AUC, regression R^2 and correlation on nonzero targets, and the
    combined-hurdle correlation on the full set (Table 3).
    """
    if not snapshots:
        return {"auc": float("nan"), "r2": float("nan"), "reg_corr": float("nan"),
                "combined_corr": float("nan")}
    device = torch.device(train_cfg.device)
    state.eval()

    all_c: List[torch.Tensor] = []
    all_m: List[torch.Tensor] = []
    all_y: List[torch.Tensor] = []
    for snap in snapshots:
        batch = snap.to_batch().to(device)
        y = snap.edge_target.float().clamp(*train_cfg.target_clip).to(device)
        out = state.backbone(batch)
        inv_e = out["investor_embeddings"][batch.edge_index[0]]
        ast_e = out["asset_embeddings"][batch.edge_index[1]]
        c_hat, m_hat = state.trade_head(inv_e, ast_e, batch.aggregate_state)
        all_c.append(c_hat.detach().cpu())
        all_m.append(m_hat.detach().cpu())
        all_y.append(y.detach().cpu())

    c = torch.cat(all_c)
    m = torch.cat(all_m)
    y = torch.cat(all_y)

    label = (y != 0).float()
    auc = auc_roc(label, c)

    mask = y != 0
    if mask.any():
        r2 = r_squared(y[mask], m[mask])
        reg_corr = pearson_corr(y[mask], m[mask])
    else:
        r2, reg_corr = float("nan"), float("nan")
    combined = torch.sigmoid(c) * m
    combined_corr = pearson_corr(y, combined)

    return {"auc": auc, "r2": r2, "reg_corr": reg_corr, "combined_corr": combined_corr}


# ----------------------------------------------------------------------
# Inference helpers
# ----------------------------------------------------------------------


@torch.no_grad()
def predict(
    state: TrainState,
    snap: HoldingsSnapshot,
    train_cfg: TrainConfig,
    aggregate_state_override: Optional[torch.Tensor] = None,
) -> Dict[str, torch.Tensor]:
    """Return the per-edge hurdle components for a single snapshot.

    If `aggregate_state_override` is provided it replaces the snapshot's
    aggregate state -- useful for counterfactual stress scenarios.
    """
    device = torch.device(train_cfg.device)
    state.to(device)
    state.eval()

    batch = snap.to_batch().to(device)
    if aggregate_state_override is not None:
        batch.aggregate_state = aggregate_state_override.to(device).float()
    out = state.backbone(batch)
    inv_e = out["investor_embeddings"][batch.edge_index[0]]
    ast_e = out["asset_embeddings"][batch.edge_index[1]]
    c_hat, m_hat = state.trade_head(inv_e, ast_e, batch.aggregate_state)
    return {
        "c_logit": c_hat.cpu(),
        "c_prob": torch.sigmoid(c_hat).cpu(),
        "m_hat": m_hat.cpu(),
        "y_hat": (torch.sigmoid(c_hat) * m_hat).cpu(),
        "investor_embeddings": out["investor_embeddings"].cpu(),
        "asset_embeddings": out["asset_embeddings"].cpu(),
    }


# ----------------------------------------------------------------------
# Checkpointing
# ----------------------------------------------------------------------


def _save_checkpoint(state: TrainState, train_cfg: TrainConfig, *, name: str) -> None:
    os.makedirs(train_cfg.checkpoint_dir, exist_ok=True)
    path = os.path.join(train_cfg.checkpoint_dir, name)
    torch.save(
        {
            "backbone": state.backbone.state_dict(),
            "mae_head": state.mae_head.state_dict(),
            "trade_head": state.trade_head.state_dict(),
        },
        path,
    )


def load_checkpoint(state: TrainState, path: str) -> None:
    ckpt = torch.load(path, map_location="cpu")
    state.backbone.load_state_dict(ckpt["backbone"])
    state.mae_head.load_state_dict(ckpt["mae_head"])
    state.trade_head.load_state_dict(ckpt["trade_head"])
