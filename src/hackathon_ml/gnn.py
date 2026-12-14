"""Сопоставимые графовые классификаторы с передачей сообщений и без неё."""

from __future__ import annotations

import math
from collections.abc import Iterable, Iterator

import numpy as np
import torch
from torch import Tensor, nn
from torch_geometric.data import Data
from torch_geometric.loader import DataLoader
from torch_geometric.nn import GINConv, global_mean_pool

HIDDEN_DIM = 32


def _mlp(input_dim: int) -> nn.Sequential:
    return nn.Sequential(nn.Linear(input_dim, HIDDEN_DIM), nn.ReLU(), nn.Linear(HIDDEN_DIM, HIDDEN_DIM))


class GraphClassifier(nn.Module):
    """Два блока кодируют узлы, а среднее по узлам даёт представление проекта."""

    def __init__(self, input_dim: int, *, message_passing: bool = True, tabular_dim: int = 0):
        super().__init__()
        self.message_passing = message_passing
        self.tabular_dim = tabular_dim
        first, second = _mlp(input_dim), _mlp(HIDDEN_DIM)
        self.first = GINConv(first) if message_passing else first
        self.second = GINConv(second) if message_passing else second
        self.output = nn.Linear(HIDDEN_DIM + tabular_dim, 1)

    def forward(self, graph: Data) -> Tensor:
        """Возвращает один логит на граф из Data или Batch."""
        x = graph.x
        if self.message_passing:
            x = self.first(x, graph.edge_index).relu()
            x = self.second(x, graph.edge_index).relu()
        else:
            x = self.first(x).relu()
            x = self.second(x).relu()
        # В Batch задана принадлежность узлов графам. Отдельный Data содержит один граф.
        batch = getattr(graph, "batch", None)
        pooled = global_mean_pool(x, batch, size=1 if batch is None else graph.num_graphs)
        if self.tabular_dim:
            tabular = getattr(graph, "tabular", None)
            if tabular is None or tabular.shape != (pooled.size(0), self.tabular_dim):
                raise ValueError("Для каждого графа нужна одна строка табличных признаков заданной ширины")
            pooled = torch.cat((pooled, tabular), dim=-1)
        return self.output(pooled).squeeze(-1)


def fit_graph_model(
    model: GraphClassifier,
    train_batches: Iterable[Data],
    *,
    epochs: int,
    lr: float,
    device: torch.device | str,
) -> list[float]:
    """Обучает сеть на переданных пакетах и возвращает среднюю потерю на проект по эпохам."""
    if epochs < 1:
        raise ValueError("Число эпох должно быть положительным")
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
                raise FloatingPointError(
                    "Функция потерь при обучении графовой модели приняла неконечное значение"
                )
            loss.backward()
            optimizer.step()
            # Учитываем размер пакета, чтобы каждый проект имел одинаковый вес.
            samples += labels.numel()
            total += value * labels.numel()
        if not samples:
            raise ValueError("В каждой эпохе нужен хотя бы один обучающий граф")
        curve.append(total / samples)
    return curve


@torch.inference_mode()
def predict_graph_probabilities(model: GraphClassifier, graphs: list[Data], batch_size: int) -> np.ndarray:
    """Возвращает N вероятностей для исторического CPU-протокола в порядке графов."""
    model.eval()
    return torch.cat([model(batch).sigmoid() for batch in DataLoader(graphs, batch_size=batch_size)]).numpy()


def build_graph_model(method: str, seed: int, n_features: int, tabular_dim: int) -> GraphClassifier:
    """Создаёт модель D, сохраняя порядок инициализации и состояние генератора."""
    torch.manual_seed(seed)
    if method == "gin_tabular":
        return GraphClassifier(n_features, tabular_dim=tabular_dim)
    gin = GraphClassifier(n_features)
    if method != "pooling":
        return gin
    pooling = GraphClassifier(n_features, message_passing=False)
    pooling.first.load_state_dict(gin.first.nn.state_dict())
    pooling.second.load_state_dict(gin.second.nn.state_dict())
    pooling.output.load_state_dict(gin.output.state_dict())
    return pooling


def paired_graph_models(
    seed: int, n_features: int, tabular_dim: int
) -> tuple[GraphClassifier, GraphClassifier]:
    """Одинаковые веса двух сетей; различается только передача сообщений."""
    torch.manual_seed(seed)
    # Обе сети создаются даже при выборе одной: это часть порядка генерации A4.
    gin = GraphClassifier(n_features, tabular_dim=tabular_dim)
    pooling = GraphClassifier(n_features, message_passing=False, tabular_dim=tabular_dim)
    pooling.first.load_state_dict(gin.first.nn.state_dict())
    pooling.second.load_state_dict(gin.second.nn.state_dict())
    pooling.output.load_state_dict(gin.output.state_dict())
    return gin, pooling
