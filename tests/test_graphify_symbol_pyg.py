"""Проверка отбора статически подтверждённых локальных связей."""

import sys
from pathlib import Path

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("torch_geometric")
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from graphify_symbol_pyg import symbol_graph
from graphify_to_pyg import build_file_graph


def test_symbol_projection_preserves_isolates_and_only_evidenced_edges():
    def node(key, path, **kind):
        return {"id": key, "source_file": path, "file_type": "code", "_origin": "ast", **kind}

    def edge(a, b, relation, **overrides):
        return dict(
            {
                "source": a,
                "target": b,
                "relation": relation,
                "source_file": "a.py",
                "source_location": "L2",
                "confidence": "EXTRACTED",
                "confidence_score": 1,
                "_origin": "ast",
            },
            **overrides,
        )

    paths = ("a.py", "b.py", "isolated.py")
    raw = {
        "directed": True,
        "graph": {"schema_version": 1, "graphify_version": "0.9.129"},
        "nodes": [
            node("a", "a.py"),
            node("b", "b.py"),
            node("klass", "a.py", _callable=True, _callable_class=True),
            node("start", "a.py", _callable=True),
            node("target", "b.py", _callable=True),
            node("external", "other.py", _callable=True),
        ],
        "links": [
            edge("a", "b", "imports"),
            edge("klass", "start", "method"),
            edge("start", "target", "calls"),
            edge("start", "klass", "calls"),
            edge("target", "start", "calls", confidence="INFERRED"),
            edge("klass", "target", "contains"),
            edge("target", "klass", "calls"),
            edge("start", "external", "calls"),
        ],
    }
    files, order = build_file_graph(raw, paths, payloads={p: b"" for p in paths})
    graph, counts = symbol_graph(raw, order, files)
    assert graph.num_nodes == 6 and graph.validate()
    assert {tuple(e) for e in graph.edge_index.T.tolist()} == {
        (0, 1),
        (0, 3),
        (3, 0),
        (0, 4),
        (4, 0),
        (1, 5),
        (5, 1),
        (3, 4),
        (4, 3),
        (4, 5),
    }
    assert counts["within_file_calls"] == 1 and counts["between_file_calls"] == 1
    assert graph.x[:, -3:].argmax(dim=1).tolist() == [0, 0, 0, 2, 1, 1]
