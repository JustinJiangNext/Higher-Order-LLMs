"""Download, encode, split, and batch small text corpora."""

from pathlib import Path
from typing import Optional, Tuple, Union
from urllib.request import Request, urlopen

import torch

from tokenizer import ByteTokenizer


TINY_SHAKESPEARE_URL = (
    "https://raw.githubusercontent.com/karpathy/char-rnn/"
    "master/data/tinyshakespeare/input.txt"
)


def download_text(
    destination: Union[str, Path],
    url: str = TINY_SHAKESPEARE_URL,
    overwrite: bool = False,
) -> Path:
    """Download a UTF-8 corpus once, using only the Python standard library."""

    destination = Path(destination)
    if destination.exists() and not overwrite:
        return destination

    destination.parent.mkdir(parents=True, exist_ok=True)
    request = Request(url, headers={"User-Agent": "tiny-transformer-tutorial/1.0"})
    try:
        with urlopen(request, timeout=60) as response:
            payload = response.read()
        payload.decode("utf-8")  # Validate before replacing a useful local file.
        destination.write_bytes(payload)
    except Exception as exc:
        raise RuntimeError(
            f"Could not download the corpus from {url}. "
            f"Place a UTF-8 .txt file at {destination} and rerun."
        ) from exc
    return destination


def load_tokens(
    path: Union[str, Path],
    tokenizer: Optional[ByteTokenizer] = None,
    train_fraction: float = 0.9,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Read a corpus and return contiguous train/validation token tensors."""

    if not 0.0 < train_fraction < 1.0:
        raise ValueError("train_fraction must be between 0 and 1")
    tokenizer = tokenizer or ByteTokenizer()
    text = Path(path).read_text(encoding="utf-8")
    if not text.strip():
        raise ValueError(f"Corpus is empty: {path}")

    tokens = torch.tensor(tokenizer.encode(text), dtype=torch.long)
    split_index = int(len(tokens) * train_fraction)
    return tokens[:split_index], tokens[split_index:]


class TokenBatcher:
    """Randomly sample next-token training windows from a 1-D token tensor."""

    def __init__(
        self,
        tokens: torch.Tensor,
        block_size: int,
        batch_size: int,
        device: torch.device,
    ) -> None:
        if tokens.ndim != 1:
            raise ValueError("tokens must be a 1-D tensor")
        if len(tokens) <= block_size:
            raise ValueError(
                f"Need more than block_size={block_size} tokens; got {len(tokens)}"
            )
        self.tokens = tokens.cpu()
        self.block_size = block_size
        self.batch_size = batch_size
        self.device = device

    def next(self) -> Tuple[torch.Tensor, torch.Tensor]:
        max_start = len(self.tokens) - self.block_size - 1
        starts = torch.randint(max_start + 1, (self.batch_size,))
        x = torch.stack(
            [self.tokens[start : start + self.block_size] for start in starts]
        )
        y = torch.stack(
            [self.tokens[start + 1 : start + self.block_size + 1] for start in starts]
        )
        return x.to(self.device), y.to(self.device)

