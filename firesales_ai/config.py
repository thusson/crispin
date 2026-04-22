"""Hyperparameters for the graph-transformer architecture and training loop.

Defaults match Table 2 of Clayton & Coppola (2026).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Tuple


@dataclass
class FeatureSchema:
    """Schema describing node features.

    Node features are a mix of numerical and categorical columns. Numerical
    columns are expected to be pre-standardised (zero mean, unit variance) on
    the training set. Categorical columns are integer-encoded and passed
    through learned embedding tables of dimension `d_c`.

    Attributes:
        numerical: ordered names of numerical feature columns.
        categorical: mapping from column name to cardinality (number of levels,
            with level 0 reserved for unknown / padding).
    """

    numerical: List[str] = field(default_factory=list)
    categorical: Dict[str, int] = field(default_factory=dict)

    @property
    def num_numerical(self) -> int:
        return len(self.numerical)

    @property
    def num_categorical(self) -> int:
        return len(self.categorical)

    def raw_dim(self, d_c: int) -> int:
        return self.num_numerical + self.num_categorical * d_c


@dataclass
class ModelConfig:
    """Architecture hyperparameters (Table 2A)."""

    d_h: int = 256                      # hidden dimension
    d_e: int = 128                      # final embedding dimension
    num_layers: int = 3                 # L, message-passing layers
    num_heads: int = 4                  # S_A, attention heads per layer
    d_c: int = 16                       # categorical embedding dimension
    dropout: float = 0.1

    # Feature schemas for investors and assets (populated at construction time
    # from the user's data).
    investor_features: FeatureSchema = field(default_factory=FeatureSchema)
    asset_features: FeatureSchema = field(default_factory=FeatureSchema)

    # Head hidden dims. The paper specifies feed-forward heads but does not
    # give an exact hidden size; we use d_h by default which is consistent
    # with the ~1.3M total parameter count reported in Section 4.1.
    head_hidden: int = 256

    # Aggregate state dimensionality. Section 3 uses a scalar (FSI).
    aggregate_state_dim: int = 1

    def __post_init__(self) -> None:
        if self.d_h % self.num_heads != 0:
            raise ValueError(
                f"d_h ({self.d_h}) must be divisible by num_heads ({self.num_heads})."
            )


@dataclass
class TrainConfig:
    """Training hyperparameters (Table 2B and Section 4.1)."""

    # Phase 1: masked autoencoder pretraining
    mae_epochs: int = 50
    mae_mask_rate: float = 0.35

    # Phase 2: supervised fine-tuning
    supervised_epochs: int = 500
    early_stopping_patience: int = 5    # epochs of no validation improvement

    # Optimizer
    learning_rate: float = 1e-3
    weight_decay: float = 1e-2
    lr_plateau_factor: float = 0.5
    lr_plateau_patience: int = 2

    # Target clipping (Section 3, footnote 3)
    target_clip: Tuple[float, float] = (-5.0, 5.0)

    # Device / performance
    device: str = "cuda"
    num_workers: int = 0                # one graph per quarter loaded serially
    amp: bool = True                    # mixed precision on H100s
    seed: int = 0

    # Checkpointing
    checkpoint_dir: str = "checkpoints"
