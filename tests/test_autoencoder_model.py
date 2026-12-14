import math
import unittest
from unittest.mock import patch

import torch

from autoencoder.model import MaskedAutoencoder


class MaskedAutoencoderTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(42)
        self.model = MaskedAutoencoder(
            [3, 4], 2, embed_dim=16, num_heads=2, depth=1, hidden_width=8
        )
        self.numbers = torch.tensor([[1.0, 2.0], [3.0, 4.0]])
        self.categories = torch.tensor([[0, 3], [2, 1]])

    def test_hidden_values_cannot_change_predictions(self):
        visible = torch.tensor([[0, 2], [1, 3]])
        expected = self.model.reconstruct(self.numbers, self.categories, visible)
        changed = self.model.reconstruct(
            torch.tensor([[1.0, -20.0], [-30.0, 4.0]]),
            torch.tensor([[0, 1], [1, 1]]),
            visible,
        )
        self.assertEqual(
            expected[0].tolist(),
            [[False, True, False, True], [True, False, True, False]],
        )
        torch.testing.assert_close(expected[1], changed[1])
        for earlier, later in zip(expected[2], changed[2]):
            torch.testing.assert_close(earlier, later)

    def test_loss_counts_only_hidden_cells(self):
        for param in self.model.decoder.parameters():
            torch.nn.init.zeros_(param)
        for head in [self.model.numeric_head, *self.model.category_heads]:
            torch.nn.init.zeros_(head.bias)
        # Hide row 0's first category and last number; reverse this in row 1.
        ranks = torch.tensor([[0.0, 2.0, 3.0, 1.0], [3.0, 0.0, 1.0, 2.0]])
        with patch("autoencoder.model.torch.rand", return_value=ranks):
            loss = self.model(self.numbers, self.categories, 0.5)
        self.assertAlmostEqual(
            loss.item(), (math.log(3) + 4 + math.log(4) + 9) / 4, places=5
        )

    def test_one_batch_and_frozen_probe_shape(self):
        x_num = self.numbers.repeat(8, 1)
        x_cat = self.categories.repeat(8, 1)
        loss = self.model(x_num, x_cat, 0.5)
        self.assertTrue(torch.isfinite(loss))
        loss.backward()
        for layer in [
            self.model.encoder.blocks[0].attn.qkv,
            self.model.numeric_head,
            *self.model.category_heads,
        ]:
            self.assertGreater(layer.weight.grad.abs().sum().item(), 0)
        self.assertEqual(self.model.encode(x_num, x_cat).shape, (16, 16))

    def test_one_row_keeps_context_and_target(self):
        for ratio in (0.001, 0.999):
            loss = self.model(self.numbers[:1], self.categories[:1], ratio)
            self.assertTrue(torch.isfinite(loss))
        with self.assertRaises(ValueError):
            self.model(self.numbers, self.categories, 1.0)

    def test_fixed_shape_loss_and_gradients_match_masked_rows(self):
        # Include a column with no masked rows and a short final batch.
        for n in (1, 5):
            x = torch.randn(n, 2)
            cat = torch.stack([torch.randint(size, (n,)) for size in (3, 4)], dim=1)
            ranks = torch.rand(n, 4)
            ranks[:, 0] = 2
            with patch("autoencoder.model.torch.rand", return_value=ranks):
                actual = self.model(x, cat, 0.5)
            hidden, numbers, logits = self.model.reconstruct(
                x, cat, ranks.argsort(1)[:, 2:]
            )
            mask = hidden[:, 2:]
            reference = (numbers[mask] - x[mask]).square().sum()
            for col, scores in enumerate(logits):
                reference += torch.nn.functional.cross_entropy(
                    scores, cat[hidden[:, col], col], reduction="sum"
                )
            reference /= n * 2
            torch.testing.assert_close(actual, reference)
            grads = torch.autograd.grad(actual, self.model.parameters())
            expected = torch.autograd.grad(reference, self.model.parameters())
            for a, b in zip(grads, expected):
                torch.testing.assert_close(a, b)
