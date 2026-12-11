"""A resumed graph must describe the same staged source as its checkpoint."""
import json
from pathlib import Path

import pytest


def test_resume_rejects_source_changed_after_qualification(tmp_path, monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    from graph_corpus import checked_object
    from graph_features import extract_graph_features

    source = tmp_path / "source"
    source.mkdir()
    code = source / "module.py"
    code.write_text("def f(): return 1\n", encoding="utf-8")
    graph = tmp_path / "graph.json"
    graph.write_text(json.dumps({
        "directed": True, "graph": {"schema_version": 1, "graphify_version": "0.9.129"},
        "nodes": [{"id": "f", "source_file": "module.py", "file_type": "code", "_origin": "ast", "_callable": True}],
        "links": [],
    }), encoding="utf-8")
    log = tmp_path / "parser.log"
    log.write_text("", encoding="utf-8")
    identity = {"repo_id": 1, "sha": "0" * 40, "recipe": "1" * 20}
    features = extract_graph_features(graph, source, log)
    (tmp_path / "result.json").write_text(json.dumps({**identity, **features}), encoding="utf-8")

    assert checked_object(tmp_path, identity)["usable_for_ml"]
    code.write_text("def f(): return 2\n", encoding="utf-8")
    with pytest.raises(ValueError, match="cache artifact mismatch"):
        checked_object(tmp_path, identity)
