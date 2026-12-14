"""Контракты общего графового пакета и совместимых точек импорта."""

import ast
import hashlib
import sys
from pathlib import Path

import pytest
import torch
from torch_geometric.data import Data


def test_graph_modules_do_not_need_experiment_or_worker_imports(monkeypatch):
    for name in ("graph_features", "graphify_worker", "graph_exploratory", "graph_d2"):
        monkeypatch.setitem(sys.modules, name, None)
    from hackathon_ml import graph_data, graph_syntax

    syntax = graph_syntax.measure_syntax("main.py", b"def f():\n    print(1)\n", {"main.py"}, {})
    assert syntax.state == "syntax_ok"
    assert syntax.declarations == {("function", 1, "f"): 1}
    assert syntax.calls == {(2, "print")}
    assert len(graph_data.LANGUAGES) == 15


@pytest.mark.parametrize("width,parameters", [(19, 3841), (26, 4065), (154, 8161)])
def test_paired_model_factory_keeps_inputs_weights_and_parameter_counts(width, parameters):
    from hackathon_ml.gnn import paired_graph_models

    gin, pooling = paired_graph_models(7, width, 0)
    assert sum(p.numel() for p in gin.parameters()) == parameters
    assert sum(p.numel() for p in pooling.parameters()) == parameters
    for first, second in (
        (gin.first.nn, pooling.first),
        (gin.second.nn, pooling.second),
        (gin.output, pooling.output),
    ):
        for a, b in zip(first.parameters(), second.parameters(), strict=True):
            assert torch.equal(a, b)
    graph = Data(x=torch.ones(2, width), edge_index=torch.empty((2, 0), dtype=torch.long), num_nodes=2)
    torch.testing.assert_close(gin(graph), pooling(graph), rtol=0, atol=0)


def test_legacy_adapters_export_package_implementations():
    from hackathon_ml import graph_analysis, graph_data, graph_syntax
    from scripts import graph_a3, graph_a3_syntax, graphify_symbol_pyg, graphify_to_pyg

    assert graphify_to_pyg.build_file_graph is graph_data.build_file_graph
    assert graphify_to_pyg.FileFeatureScaler is graph_data.FileFeatureScaler
    assert graphify_symbol_pyg.symbol_graph is graph_data.symbol_graph
    assert graph_a3_syntax.measure_syntax is graph_syntax.measure_syntax
    assert graph_a3.analyze is graph_analysis.analyze
    assert graph_a3.eligible_at is graph_analysis.eligible_at


def test_recipe_dependencies_are_unique_and_cover_extracted_modules():
    from hackathon_ml.recipes import DEPENDENCIES

    for paths in DEPENDENCIES.values():
        assert len(paths) == len(set(paths))
    assert "src/hackathon_ml/embedding_cache.py" in DEPENDENCIES["A4"]
    assert "src/hackathon_ml/evaluation/graph.py" in DEPENDENCIES["D"]


def test_canonical_id_hash_does_not_sort_or_escape_unicode():
    from hackathon_ml.artifacts import digest_ids

    assert digest_ids(["я", "alpha"]) == hashlib.sha256('["я","alpha"]'.encode()).hexdigest()
    assert digest_ids(["я", "alpha"]) != digest_ids(["alpha", "я"])


def test_reusable_package_has_no_script_imports_or_path_injection():
    import hackathon_ml

    forbidden = {
        "scripts",
        "experiments",
        "graphify_worker",
        "graph_exploratory",
        "graph_d2",
        "graph_a3_study",
    }
    for path in Path(hackathon_ml.__file__).parent.rglob("*.py"):
        for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
            if isinstance(node, ast.Import):
                assert not any(alias.name.split(".")[0] in forbidden for alias in node.names), path
            if isinstance(node, ast.ImportFrom) and node.level == 0:
                assert (node.module or "").split(".")[0] not in forbidden, path
            if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute):
                assert ast.unparse(node.func) not in {"sys.path.insert", "sys.path.append"}, path
