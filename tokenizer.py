"""A dependency-free, reversible UTF-8 byte tokenizer."""

from typing import Iterable, List


class ByteTokenizer:
    """Map UTF-8 text to byte IDs in [0, 255] and back.

    This is intentionally simpler than a learned BPE/SentencePiece tokenizer.
    It works for every language that UTF-8 supports and requires no fitting.
    """

    vocab_size = 256

    def encode(self, text: str) -> List[int]:
        return list(text.encode("utf-8"))

    def decode(self, token_ids: Iterable[int]) -> str:
        values = [int(token_id) for token_id in token_ids]
        if any(token_id < 0 or token_id >= self.vocab_size for token_id in values):
            raise ValueError("byte token IDs must be between 0 and 255")
        return bytes(values).decode("utf-8", errors="replace")

    def __len__(self) -> int:
        return self.vocab_size

