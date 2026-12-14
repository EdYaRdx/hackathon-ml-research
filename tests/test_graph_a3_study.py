"""Проверки изоляции преобразований и точных тестовых ID в A3."""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

pytest.importorskip("torch")
pytest.importorskip("torch_geometric")
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "experiments"))

from graph_a3_study import fold, graph_inputs, subset_expanded, train_transform


def test_missing_values_are_imputed_on_train_only():
    values = pd.DataFrame([[0.0, np.nan], [3.0, np.nan], [999.0, 8.0]], index=["a", "b", "c"])
    train, test = values.loc[["a", "b"]], values.loc[["c"]]
    original = values.copy(deep=True)
    x, v = train_transform(values, train, test)
    np.testing.assert_allclose(x[:, 0], [-1, 1])
    assert v[0, 0] > 8
    np.testing.assert_array_equal(x[:, -1], [1, 1])
    assert v[0, -1] == 0
    pd.testing.assert_frame_equal(values, original)


def test_expanded_comparison_preserves_historical_test_ids():
    scores = pd.DataFrame(
        {
            "event": ["e"] * 4,
            "split": ["train", "train", "test", "test"],
            "project_id": ["a", "b", "c", "d"],
            "score": [0.0, 1.0, 0.2, 0.8],
        }
    )
    spec = fold("e", ["a", "b"], ["d"])
    subset = subset_expanded(scores, [spec])
    assert subset.project_id.to_list() == ["a", "b", "d"]
    with pytest.raises(ValueError):
        fold("e", ["a"], ["a"])


def test_a3_gnn_cannot_distinguish_unknown_edges_from_confirmed_zero():
    """Фиксирует ограничение выполненного A3 для последующего сравнения с A4."""
    import torch

    frame = pd.DataFrame(index=["confirmed", "unknown"])
    nodes = [[".py", 20, 2, 1, 0], [".py", 10, 1, 0, 0]]
    rows = {
        key: {"projection": {"nodes": nodes, "edges": [], "import_edges_known": known}}
        for key, known in (("confirmed", True), ("unknown", False))
    }
    inputs = graph_inputs(frame, rows)
    a, b = inputs.graphs["confirmed"], inputs.graphs["unknown"]
    assert torch.equal(a.x, b.x)
    assert torch.equal(a.edge_index, b.edge_index)
    assert not hasattr(a, "import_edges_known")
    assert not hasattr(b, "import_edges_known")
