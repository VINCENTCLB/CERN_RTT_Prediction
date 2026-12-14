"""Define the MLP model and calculate prediction errors."""

import numpy as np
import torch
from torch import nn


class MLP:
    def __init__(
        self,
        input_features,
        category_sizes=None,
        loss="huber",
        dropout=0.0,
        weight_decay=0.0,
        embedding_dim=8,
        hidden_width=32,
        learning_rate=0.001,
        device="cpu",
    ):
        """Build the MLP, its category embeddings, and its optimizer."""
        if category_sizes is None:
            category_sizes = []
        self.device = torch.device(device)
        self.embeddings = nn.ModuleList()
        for size in category_sizes:
            self.embeddings.append(nn.Embedding(size, embedding_dim))
        self.embeddings.to(self.device)
        input_size = input_features + embedding_dim * len(category_sizes)
        layers = [nn.Linear(input_size, hidden_width), nn.ReLU()]
        if dropout:
            layers.append(nn.Dropout(dropout))
        layers.append(nn.Linear(hidden_width, 1))
        self.model = nn.Sequential(*layers).to(self.device)
        parameters = list(self.model.parameters()) + list(self.embeddings.parameters())
        self.optimizer = torch.optim.Adam(
            parameters, lr=learning_rate, weight_decay=weight_decay
        )
        self.loss = nn.L1Loss() if loss == "mae" else nn.SmoothL1Loss()

    def forward(self, numbers, categories=None):
        """Combine number and category inputs and calculate a prediction."""
        if categories is not None:
            parts = [numbers]
            for index, embedding in enumerate(self.embeddings):
                parts.append(embedding(categories[:, index]))
            numbers = torch.cat(parts, dim=1)
        return self.model(numbers)

    def train_batch(self, numbers, categories, target):
        """Update the model with one batch and return its errors."""
        self.model.train()
        self.embeddings.train()
        labels = ((target - self.center) / self.scale).astype("float32")
        labels = torch.from_numpy(labels).view(-1, 1).to(self.device)
        numbers = numbers.to(self.device)
        categories = categories.to(self.device)
        self.optimizer.zero_grad()
        predictions = self.forward(numbers, categories)
        loss = self.loss(predictions, labels)
        error = (
            predictions.detach().flatten().cpu().numpy() * self.scale
            + self.center
            - target
        )
        loss.backward()
        self.optimizer.step()
        return (
            float(loss.item()),
            float(np.abs(error).mean()),
            float(np.sqrt(np.square(error).mean())),
        )

    def predict_batch(self, numbers, categories):
        """Predict RTT change for one batch in the source units."""
        self.model.eval()
        self.embeddings.eval()
        with torch.no_grad():
            prediction = (
                self.forward(numbers.to(self.device), categories.to(self.device))
                .flatten()
                .cpu()
                .numpy()
            )
        return prediction * self.scale + self.center

    def fit(self, features, target, epochs, seed):
        """Fit the model on number inputs for the requested epochs."""
        self.center = float(np.median(target))
        self.scale = float(np.quantile(target, 0.75) - np.quantile(target, 0.25))
        if self.scale < 1e-8:
            self.scale = 1.0
        inputs = torch.from_numpy(features).to(self.device)
        labels = ((target - self.center) / self.scale).astype("float32")
        labels = torch.from_numpy(labels).view(-1, 1).to(self.device)
        generator = torch.Generator().manual_seed(seed)
        for epoch in range(epochs):
            self.model.train()
            for ids in torch.randperm(len(features), generator=generator).split(256):
                ids = ids.to(self.device)
                self.optimizer.zero_grad()
                loss = self.loss(self.model(inputs[ids]), labels[ids])
                loss.backward()
                self.optimizer.step()
            print(f"Epoch {epoch + 1}/{epochs} finished", flush=True)

    def predict(self, features):
        """Predict RTT change from number inputs in the source units."""
        self.model.eval()
        with torch.no_grad():
            scaled = (
                self.model(torch.from_numpy(features).to(self.device))
                .flatten()
                .cpu()
                .numpy()
            )
        return scaled * self.scale + self.center


def metrics(target, prediction):
    """Calculate MAE and RMSE for the predictions."""
    error = np.asarray(prediction, dtype=np.float64) - np.asarray(
        target, dtype=np.float64
    )
    return {
        "mae": float(np.mean(np.abs(error))),
        "rmse": float(np.sqrt(np.mean(error**2))),
    }
