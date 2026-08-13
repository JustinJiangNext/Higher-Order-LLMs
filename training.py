"""Device selection, evaluation, optimization, and checkpoint helpers."""

import random
from dataclasses import asdict
from pathlib import Path
from typing import Dict, List, Optional, Tuple, Union

import torch

from config import ModelConfig, TrainConfig
from data import TokenBatcher
from model import TinyTransformerLM


def best_device() -> torch.device:
    """Prefer Apple MPS, then CUDA, and always retain a CPU fallback."""

    if torch.backends.mps.is_available():
        return torch.device("mps")
    if torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


def seed_everything(seed: int = 1337) -> None:
    random.seed(seed)
    torch.manual_seed(seed)


@torch.no_grad()
def estimate_loss(
    model: TinyTransformerLM,
    train_batcher: TokenBatcher,
    validation_batcher: TokenBatcher,
    eval_batches: int,
) -> Dict[str, float]:
    was_training = model.training
    model.eval()
    losses: Dict[str, float] = {}
    for name, batcher in (
        ("train", train_batcher),
        ("validation", validation_batcher),
    ):
        values = []
        for _ in range(eval_batches):
            x, y = batcher.next()
            _, loss = model(x, y)
            values.append(float(loss.item()))
        losses[name] = sum(values) / len(values)
    model.train(was_training)
    return losses


def save_checkpoint(
    path: Union[str, Path],
    model: TinyTransformerLM,
    optimizer: torch.optim.Optimizer,
    train_config: TrainConfig,
    step: int,
    history: List[Dict[str, float]],
) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "model": model.state_dict(),
            "optimizer": optimizer.state_dict(),
            "model_config": asdict(model.config),
            "train_config": asdict(train_config),
            "step": step,
            "history": history,
        },
        path,
    )
    return path


def load_model(
    path: Union[str, Path], device: Optional[torch.device] = None
) -> Tuple[TinyTransformerLM, dict]:
    """Restore a trained model and return it with the full checkpoint."""

    device = device or best_device()
    checkpoint = torch.load(path, map_location=device, weights_only=False)
    model = TinyTransformerLM(ModelConfig(**checkpoint["model_config"]))
    model.load_state_dict(checkpoint["model"])
    model.to(device).eval()
    return model, checkpoint


def train_model(
    model: TinyTransformerLM,
    train_batcher: TokenBatcher,
    validation_batcher: TokenBatcher,
    config: TrainConfig,
) -> List[Dict[str, float]]:
    """Run a transparent single-device training loop."""

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=config.learning_rate,
        weight_decay=config.weight_decay,
    )
    history: List[Dict[str, float]] = []
    model.train()

    for step in range(1, config.max_steps + 1):
        x, y = train_batcher.next()
        _, loss = model(x, y)
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), config.grad_clip)
        optimizer.step()

        should_evaluate = step == 1 or step % config.eval_interval == 0
        if should_evaluate or step == config.max_steps:
            metrics = estimate_loss(
                model, train_batcher, validation_batcher, config.eval_batches
            )
            record = {"step": float(step), **metrics}
            history.append(record)
            print(
                f"step {step:>5} | train {metrics['train']:.4f} | "
                f"validation {metrics['validation']:.4f}"
            )

    if config.checkpoint_path:
        checkpoint = save_checkpoint(
            config.checkpoint_path,
            model,
            optimizer,
            config,
            config.max_steps,
            history,
        )
        print(f"saved checkpoint: {checkpoint}")
    return history

