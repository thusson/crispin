"""Graph-transformer model for holdings data (Clayton & Coppola, 2026).

Implements the architecture described in "Financial Regulation and AI: A Faustian
Bargain?" An attention-augmented graph neural network over the bipartite
investor-asset holdings graph, with an MAE pretraining phase and a hurdle trade
prediction fine-tuning phase.
"""

from firesales_ai.config import ModelConfig, TrainConfig
from firesales_ai.model import GraphTransformer
from firesales_ai.heads import MAEHead, TradePredictionHead
from firesales_ai.losses import mae_loss, trade_prediction_loss
from firesales_ai.data import HoldingsSnapshot, HoldingsDataset
from firesales_ai.train import pretrain_mae, finetune_supervised

__all__ = [
    "ModelConfig",
    "TrainConfig",
    "GraphTransformer",
    "MAEHead",
    "TradePredictionHead",
    "mae_loss",
    "trade_prediction_loss",
    "HoldingsSnapshot",
    "HoldingsDataset",
    "pretrain_mae",
    "finetune_supervised",
]
