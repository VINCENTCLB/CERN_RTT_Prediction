"""Masked autoencoder for the shared flow preprocessing schema."""

import torch
from torch import nn
from torch.nn import functional as F

from architecture.encoder import FlowVisionTransformer


class MaskedAutoencoder(nn.Module):
    """Encode visible columns and reconstruct the hidden values in each row."""

    def __init__(
        self, category_sizes, num_numeric, *, embed_dim, num_heads, depth, hidden_width
    ):
        super().__init__()
        if min(embed_dim, num_heads, depth, hidden_width) < 1 or embed_dim % num_heads:
            raise ValueError(
                "Use positive dimensions and embed_dim divisible by num_heads"
            )
        if not category_sizes or min(category_sizes) < 2 or num_numeric < 1:
            raise ValueError("Expected categorical vocabularies and numerical features")
        self.encoder = FlowVisionTransformer(
            cat_cardinalities=category_sizes,
            num_continuous=num_numeric,
            embed_dim=embed_dim,
            num_heads=num_heads,
            depth=depth,
        )
        self.decoder = nn.Sequential(nn.Linear(embed_dim, hidden_width), nn.GELU())
        self.numeric_head = nn.Linear(hidden_width, num_numeric)
        self.category_heads = nn.ModuleList(
            nn.Linear(hidden_width, size) for size in category_sizes
        )

    def encode(self, x_num, x_cat):
        """Return one vector per complete flow for a downstream RTT probe."""
        return self.encoder(x_cat=x_cat, x_cont=x_num).mean(dim=1)

    def reconstruct(self, x_num, x_cat, visible):
        """Return the hidden mask, numerical predictions and masked categorical logits."""
        tokens = self.encoder(x_cat=x_cat, x_cont=x_num, masks=visible)
        latent = self.decoder(tokens.mean(dim=1))
        hidden = torch.ones(
            (len(x_num), self.encoder.num_tokens), dtype=torch.bool, device=x_num.device
        )
        hidden.scatter_(1, visible, False)
        # Project only masked rows into each potentially large vocabulary.
        logits = [
            head(latent[hidden[:, col]]) for col, head in enumerate(self.category_heads)
        ]
        return hidden, self.numeric_head(latent), logits

    def forward(self, x_num, x_cat, mask_ratio):
        """Average squared error or cross-entropy over the hidden cells."""
        if not 0 < mask_ratio < 1:
            raise ValueError("mask_ratio must be between zero and one")
        if x_num.ndim != 2 or x_cat.ndim != 2 or not len(x_num):
            raise ValueError("Expected nonempty 2D feature tensors")
        if x_num.shape[1] != self.encoder.num_continuous or x_cat.shape != (
            len(x_num),
            len(self.category_heads),
        ):
            raise ValueError("Batch shape disagrees with the preprocessing schema")
        total = self.encoder.num_tokens
        masked = min(total - 1, max(1, round(total * mask_ratio)))
        order = torch.rand(len(x_num), total, device=x_num.device).argsort(dim=1)
        hidden, numbers, logits = self.reconstruct(x_num, x_cat, order[:, masked:])
        # FlowVisionTransformer tokenizes categorical columns first.
        numeric_mask = hidden[:, len(self.category_heads) :]
        loss = F.mse_loss(numbers[numeric_mask], x_num[numeric_mask], reduction="sum")
        for col, scores in enumerate(logits):
            labels = x_cat[hidden[:, col], col]
            loss = loss + F.cross_entropy(scores, labels, reduction="sum")
        return loss / (len(x_num) * masked)
