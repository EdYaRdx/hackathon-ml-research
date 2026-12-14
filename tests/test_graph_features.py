"""Проверки схемы Graphify, простого графа и сохранения неизвестных значений."""

import json
import runpy
from pathlib import Path

import pytest

functions = runpy.run_path(str(Path(__file__).resolve().parents[1] / "scripts/graph_features.py"))


@pytest.fixture(params=["historical", "package"])
def extract_graph_features(request):
    if request.param == "historical":
        return functions["extract_graph_features"]
    from hackathon_ml.graph_features import extract_graph_features

    return extract_graph_features


def small_graph(tmp_path):
    source = tmp_path / "source"
    source.mkdir()
    for name in ["a.py", "b.py"]:
        (source / name).write_text("def f(): pass\n", encoding="utf-8")
    graph = {
        "directed": True,
        "graph": {"schema_version": 1, "graphify_version": "0.9.129"},
        "nodes": [
            {"id": "a", "source_file": "a.py", "_origin": "ast", "file_type": "code", "_callable": True},
            {"id": "b", "source_file": "b.py", "_origin": "ast", "file_type": "code", "_callable": True},
        ],
        "links": [
            {"source": "a", "target": "b", "relation": "imports", "_origin": "ast"},
            {"source": "a", "target": "b", "relation": "calls", "_origin": "ast"},
        ],
    }
    path = tmp_path / "graph.json"
    path.write_text(json.dumps(graph), encoding="utf-8")
    log = tmp_path / "stderr.txt"
    log.write_text("", encoding="utf-8")
    return graph, path, source, log


def test_six_features_use_unique_pairs_and_keep_isolated_files(tmp_path, extract_graph_features):
    graph, path, source, log = small_graph(tmp_path)
    graph["links"].append(dict(graph["links"][0]))
    path.write_text(json.dumps(graph), encoding="utf-8")
    (source / "empty.py").write_text("", encoding="utf-8")
    result = extract_graph_features(path, source, log)
    assert result["usable_for_ml"]
    assert result["source_files"] == 3
    assert result["functions_per_file"] == pytest.approx(2 / 3)
    assert result["classes_per_file"] == 0
    assert result["imports_per_file"] == pytest.approx(1 / 3)
    assert result["calls_per_function"] == 0.5
    assert result["largest_import_component_share"] == pytest.approx(2 / 3)


@pytest.mark.parametrize(
    "problem", ["missing_graph", "missing_log", "syntax_warning", "mismatched_inventory"]
)
def test_incomplete_graphs_do_not_become_zero_complexity(tmp_path, problem, extract_graph_features):
    _, path, source, log = small_graph(tmp_path)
    if problem == "missing_graph":
        path.unlink()
    elif problem == "missing_log":
        log.unlink()
    elif problem == "syntax_warning":
        log.write_text(
            "warning: 1 file(s) had syntax errors and may be partially extracted", encoding="utf-8"
        )
    else:
        (source / "b.py").unlink()
    result = extract_graph_features(path, source, log)
    assert not result["usable_for_ml"]
    assert all(result[name] is None for name in functions["FEATURES"])


@pytest.mark.parametrize(
    "problem",
    ["version", "schema", "direction", "dangling_edge", "duplicate_id", "non_object", "bad_metadata"],
)
def test_invalid_graph_contract_is_rejected(tmp_path, problem, extract_graph_features):
    graph, path, source, log = small_graph(tmp_path)
    if problem == "version":
        graph["graph"]["graphify_version"] = "0.9.130"
    elif problem == "schema":
        graph["graph"]["schema_version"] = 2
    elif problem == "direction":
        graph["directed"] = False
    elif problem == "dangling_edge":
        graph["links"][0]["target"] = "missing"
    elif problem == "duplicate_id":
        graph["nodes"].append(dict(graph["nodes"][0]))
    elif problem == "non_object":
        graph = []
    else:
        graph["graph"] = None
    path.write_text(json.dumps(graph), encoding="utf-8")
    with pytest.raises(ValueError):
        extract_graph_features(path, source, log)


@pytest.mark.parametrize("problem", ["benign", "syntax_error", "stale_hash"])
def test_symbol_free_warning_needs_matching_independent_review(tmp_path, problem, extract_graph_features):
    _, path, source, log = small_graph(tmp_path)
    log.write_text("warning: 1 code file(s) yielded no symbols (0 MB) — entrypoint", encoding="utf-8")
    blocked = extract_graph_features(path, source, log)
    assert not blocked["usable_for_ml"]
    review = {key: blocked[key] for key in ["graph_sha256", "source_tree_sha256", "parser_log_sha256"]}
    review.update(
        graphify_version="0.9.129",
        files_checked=2,
        syntax_error_files=int(problem == "syntax_error"),
        benign_symbol_free_files=1,
    )
    if problem == "stale_hash":
        review["graph_sha256"] = "outdated"
    review_path = tmp_path / "review.json"
    review_path.write_text(json.dumps(review), encoding="utf-8")
    if problem == "stale_hash":
        with pytest.raises(ValueError):
            extract_graph_features(path, source, log, review_path)
    else:
        result = extract_graph_features(path, source, log, review_path)
        assert result["usable_for_ml"] == (problem == "benign")
        if problem == "syntax_error":
            assert all(result[name] is None for name in functions["FEATURES"])
