import sys
import unittest
from pathlib import Path

import torch


PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from config import ModelConfig, TrainConfig
from data import TokenBatcher
from model import TinyTransformerLM
from tokenizer import ByteTokenizer
from training import train_model


class TinyTransformerTests(unittest.TestCase):
    def setUp(self) -> None:
        torch.manual_seed(7)
        self.config = ModelConfig(
            block_size=8,
            n_layers=2,
            n_heads=4,
            d_model=32,
            dropout=0.0,
        )

    def test_utf8_tokenizer_round_trip(self) -> None:
        tokenizer = ByteTokenizer()
        text = "Small model — tiny test 🚀"
        self.assertEqual(tokenizer.decode(tokenizer.encode(text)), text)

    def test_forward_loss_and_generation(self) -> None:
        model = TinyTransformerLM(self.config)
        x = torch.randint(0, 256, (2, self.config.block_size))
        logits, loss = model(x, x)
        self.assertEqual(tuple(logits.shape), (2, self.config.block_size, 256))
        self.assertTrue(torch.isfinite(loss))
        generated = model.generate(x[:, :2], max_new_tokens=3, temperature=0)
        self.assertEqual(tuple(generated.shape), (2, 5))

    def test_causal_mask_blocks_future_information(self) -> None:
        model = TinyTransformerLM(self.config).eval()
        first = torch.tensor([[1, 2, 3, 4, 5, 6, 7, 8]])
        second = torch.tensor([[1, 2, 3, 99, 98, 97, 96, 95]])
        first_logits, _ = model(first)
        second_logits, _ = model(second)
        self.assertTrue(torch.allclose(first_logits[:, :3], second_logits[:, :3]))

    def test_two_training_steps(self) -> None:
        model = TinyTransformerLM(self.config)
        tokens = torch.arange(256, dtype=torch.long).repeat(2)
        batcher = TokenBatcher(tokens, block_size=8, batch_size=2, device=torch.device("cpu"))
        config = TrainConfig(
            batch_size=2,
            max_steps=2,
            eval_interval=1,
            eval_batches=1,
            checkpoint_path=None,
        )
        history = train_model(model, batcher, batcher, config)
        self.assertEqual(len(history), 2)
        self.assertTrue(all(torch.isfinite(torch.tensor(row["train"])) for row in history))


if __name__ == "__main__":
    unittest.main()

