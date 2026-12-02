"""Small JEPA-style tabular prototype; this is not an exact T-JEPA reproduction."""

from copy import deepcopy

import torch
from torch import nn
from torch.nn import functional as F


class FieldTokenizer(nn.Module):
    def __init__(self, num_continuous, cat_cardinalities, embed_dim):
        super().__init__()
        self.num_continuous = num_continuous
        self.cat_cardinalities = list(cat_cardinalities)
        self.continuous = nn.ModuleList(nn.Linear(1, embed_dim) for _ in range(num_continuous))
        self.categorical = nn.ModuleList(nn.Embedding(size, embed_dim) for size in cat_cardinalities)
        self.num_tokens = num_continuous + len(cat_cardinalities)
        self.field_identity = nn.Parameter(torch.zeros(1, self.num_tokens, embed_dim))
        nn.init.normal_(self.field_identity, std=0.02)

    def forward(self, x_num, x_cat):
        if x_num.ndim != 2 or x_cat.ndim != 2 or x_num.shape[0] != x_cat.shape[0]:
            raise ValueError('x_num and x_cat must be 2D tensors with the same batch size')
        if x_num.shape[1] != self.num_continuous or x_cat.shape[1] != len(self.cat_cardinalities):
            raise ValueError('Input feature counts do not match the tokenizer configuration')
        tokens = [layer(x_num[:, i:i + 1]) for i, layer in enumerate(self.continuous)]
        tokens.extend(layer(x_cat[:, i]) for i, layer in enumerate(self.categorical))
        return torch.stack(tokens, dim=1) + self.field_identity


def transformer(embed_dim, heads, depth):
    layer = nn.TransformerEncoderLayer(
        d_model=embed_dim, nhead=heads, dim_feedforward=embed_dim * 4,
        dropout=0.0, activation='gelu', batch_first=True,
    )
    return nn.TransformerEncoder(layer, num_layers=depth, enable_nested_tensor=False)


class TinyJEPA(nn.Module):
    """Predict held-out start-feature embeddings from visible start features.

    A target tokenizer and encoder are initialized from the context network and
    updated by EMA. Labels and end-event fields must not be passed to either
    branch. No anti-collapse guarantee is provided by this prototype.
    """

    def __init__(self, num_continuous, cat_cardinalities, embed_dim=32, heads=4, depth=1):
        super().__init__()
        if num_continuous + len(cat_cardinalities) < 2:
            raise ValueError('At least two features are required for masking')
        if embed_dim % heads:
            raise ValueError('embed_dim must be divisible by heads')
        if num_continuous < 0 or any(size < 1 for size in cat_cardinalities):
            raise ValueError('Invalid feature counts or categorical cardinality')
        self.num_tokens = num_continuous + len(cat_cardinalities)
        self.context_tokenizer = FieldTokenizer(num_continuous, cat_cardinalities, embed_dim)
        self.context_encoder = transformer(embed_dim, heads, depth)
        self.target_tokenizer = deepcopy(self.context_tokenizer)
        self.target_encoder = deepcopy(self.context_encoder)
        for parameter in self.target_tokenizer.parameters():
            parameter.requires_grad_(False)
        for parameter in self.target_encoder.parameters():
            parameter.requires_grad_(False)
        self.target_tokenizer.eval()
        self.target_encoder.eval()
        self.mask_token = nn.Parameter(torch.zeros(1, 1, embed_dim))
        self.predictor_identity = nn.Parameter(torch.zeros(1, self.num_tokens, embed_dim))
        nn.init.normal_(self.mask_token, std=0.02)
        nn.init.normal_(self.predictor_identity, std=0.02)
        self.predictor = transformer(embed_dim, heads, depth)
        self.prediction_head = nn.Linear(embed_dim, embed_dim)

    def train(self, mode=True):
        super().train(mode)
        self.target_tokenizer.eval()
        self.target_encoder.eval()
        return self

    def _indices(self, batch, device, mask_ratio, target_indices):
        if target_indices is None:
            if not 0 < mask_ratio < 1:
                raise ValueError('mask_ratio must be strictly between zero and one')
            count = max(1, min(self.num_tokens - 1, round(self.num_tokens * mask_ratio)))
            target_indices = torch.rand(batch, self.num_tokens, device=device).argsort(dim=1)[:, :count]
        else:
            target_indices = target_indices.to(device=device, dtype=torch.long)
        if target_indices.ndim != 2 or target_indices.shape[0] != batch:
            raise ValueError('target_indices must have shape [batch, target_count]')
        count = target_indices.shape[1]
        if count < 1 or count >= self.num_tokens:
            raise ValueError('At least one context and one target feature are required')
        if torch.any(target_indices < 0) or torch.any(target_indices >= self.num_tokens):
            raise ValueError('Target feature index outside the valid range')
        target_indices = target_indices.sort(dim=1).values
        if count > 1 and torch.any(target_indices[:, 1:] == target_indices[:, :-1]):
            raise ValueError('Target feature indices must be unique within each row')
        mask = torch.zeros(batch, self.num_tokens, dtype=torch.bool, device=device)
        mask.scatter_(1, target_indices, True)
        all_indices = torch.arange(self.num_tokens, device=device).expand(batch, -1)
        context_indices = all_indices[~mask].reshape(batch, self.num_tokens - count)
        return context_indices, target_indices

    @staticmethod
    def _gather(tokens, indices):
        return tokens.gather(1, indices.unsqueeze(-1).expand(-1, -1, tokens.shape[-1]))

    def forward(self, x_num, x_cat, mask_ratio=0.3, target_indices=None):
        context_tokens = self.context_tokenizer(x_num, x_cat)
        batch = context_tokens.shape[0]
        if batch < 1:
            raise ValueError('Batch must contain at least one example')
        context_idx, target_idx = self._indices(batch, context_tokens.device, mask_ratio, target_indices)
        context = self.context_encoder(self._gather(context_tokens, context_idx))

        with torch.no_grad():
            target_all = self.target_encoder(self.target_tokenizer(x_num, x_cat))
            targets = self._gather(target_all, target_idx)
            # Variation is computed across samples separately for each field.
            embedding_std = target_all.std(dim=0, unbiased=False).mean()

        identity = self.predictor_identity.expand(batch, -1, -1)
        visible = context + self._gather(identity, context_idx)
        masked = self.mask_token.expand(batch, target_idx.shape[1], -1) + self._gather(identity, target_idx)
        prediction = self.prediction_head(self.predictor(torch.cat((visible, masked), dim=1))[:, context_idx.shape[1]:])
        loss = F.mse_loss(prediction, targets)
        return {'loss': loss, 'prediction': prediction, 'target': targets,
                'context_indices': context_idx, 'target_indices': target_idx,
                'embedding_std': embedding_std}

    @torch.no_grad()
    def update_target(self, momentum=0.99):
        if not 0 <= momentum <= 1:
            raise ValueError('momentum must be between zero and one')
        for source, target in ((self.context_tokenizer, self.target_tokenizer),
                               (self.context_encoder, self.target_encoder)):
            for source_parameter, target_parameter in zip(source.parameters(), target.parameters()):
                target_parameter.mul_(momentum).add_(source_parameter, alpha=1 - momentum)
