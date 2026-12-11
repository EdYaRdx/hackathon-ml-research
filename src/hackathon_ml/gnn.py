"""Small graph classifiers for the structural and no-message-passing controls."""
from __future__ import annotations

from collections.abc import Iterable, Iterator
import math

import torch
from torch import Tensor, nn
from torch_geometric.data import Data
from torch_geometric.nn import GINConv, global_mean_pool

HIDDEN_DIM = 32


def _mlp(input_dim: int) -> nn.Sequential:
    return nn.Sequential(nn.Linear(input_dim, HIDDEN_DIM), nn.ReLU(), nn.Linear(HIDDEN_DIM, HIDDEN_DIM))


class GraphClassifier(nn.Module):
    """Two matched node encoders; only the GIN variant reads edge_index."""

    def __init__(self, input_dim: int, *, message_passing: bool = True, tabular_dim: int = 0):
        super().__init__()
        self.message_passing = message_passing
        self.tabular_dim = tabular_dim
        first, second = _mlp(input_dim), _mlp(HIDDEN_DIM)
        self.first = GINConv(first) if message_passing else first
        self.second = GINConv(second) if message_passing else second
        self.output = nn.Linear(HIDDEN_DIM + tabular_dim, 1)

    def forward(self, graph: Data) -> Tensor:
        x = graph.x
        if self.message_passing:
            x = self.first(x, graph.edge_index).relu()
            x = self.second(x, graph.edge_index).relu()
        else:
            x = self.first(x).relu()
            x = self.second(x).relu()
        batch = getattr(graph, "batch", None)
        pooled = global_mean_pool(x, batch, size=1 if batch is None else graph.num_graphs)
        if self.tabular_dim:
            tabular = getattr(graph, "tabular", None)
            if tabular is None or tabular.shape != (pooled.size(0), self.tabular_dim):
                raise ValueError("Expected one row of tabular features per graph")
            pooled = torch.cat((pooled, tabular), dim=-1)
        return self.output(pooled).squeeze(-1)


def fit_graph_model(model: GraphClassifier, train_batches: Iterable[Data], *, epochs: int, lr: float,
                    device: torch.device | str) -> list[float]:
    """Fit on explicitly supplied training batches only; return per-graph mean train BCE by epoch."""
    if epochs < 1:
        raise ValueError("epochs must be positive")
    if epochs > 1 and isinstance(train_batches, Iterator):
        raise TypeError("Multiple epochs require re-iterable training batches")
    model.to(device).train()
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    loss_fn = nn.BCEWithLogitsLoss()
    curve = []
    for _ in range(epochs):
        samples, total = 0, 0.0
        for batch in train_batches:
            batch = batch.to(device)
            optimizer.zero_grad(set_to_none=True)
            logits = model(batch)
            labels = batch.y.reshape(-1).to(dtype=logits.dtype)
            loss = loss_fn(logits, labels)
            value = loss.item()
            if not math.isfinite(value):
                raise FloatingPointError("Non-finite graph training loss")
            loss.backward()
            optimizer.step()
            samples += labels.numel()
            total += value * labels.numel()
        if not samples:
            raise ValueError("Training batches must provide graphs in every epoch")
        curve.append(total / samples)
    return curve
