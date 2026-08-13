"""Central configuration for model and training experiments."""

from dataclasses import dataclass
from typing import Optional


@dataclass
class ModelConfig:
    """Architecture defaults sized for a laptop-scale teaching run."""

    vocab_size: int = 256
    block_size: int = 128
    n_layers: int = 4
    n_heads: int = 4
    d_model: int = 128
    dropout: float = 0.1
    bias: bool = False

    def __post_init__(self) -> None:
        if self.d_model % self.n_heads != 0:
            raise ValueError("d_model must be divisible by n_heads")
        if self.block_size < 2:
            raise ValueError("block_size must be at least 2")


@dataclass
class TrainConfig:
    """Conservative defaults that work on MPS and CPU."""

    batch_size: int = 32
    max_steps: int = 1_000
    learning_rate: float = 3e-4
    weight_decay: float = 0.1
    grad_clip: float = 1.0
    eval_interval: int = 100
    eval_batches: int = 20
    checkpoint_path: Optional[str] = "checkpoints/tiny_transformer.pt"

