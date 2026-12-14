from pathlib import Path

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("torch_geometric")


def test_file_features_and_qualified_calls_preserve_isolates(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    from graphify_to_pyg import LANGUAGES, FileFeatureScaler, build_file_graph

    def node(id_, file, **flags):
        return {"id": id_, "source_file": file, "_origin": "ast", "file_type": "code", **flags}

    def call(a, b, file, confidence, score=1):
        return {
            "source": a,
            "target": b,
            "source_file": file,
            "source_location": "L1",
            "relation": "calls",
            "_origin": "ast",
            "confidence": confidence,
            "confidence_score": score,
        }

    g = {
        "directed": True,
        "graph": {"schema_version": 1, "graphify_version": "0.9.129"},
        "nodes": [
            node("a", "a.py", _callable=True),
            node("b", "b.ts", _callable=True, _callable_class=True),
            node("c", "empty.py"),
            node("d", "isolated.ts", _callable=True),
        ],
        "links": [
            call("a", "b", "a.py", "EXTRACTED"),
            call("a", "b", "a.py", "EXTRACTED"),
            call("a", "d", "a.py", "INFERRED"),
            call("b", "d", "b.ts", "EXTRACTED", 0.8),
            call("a", "c", "a.py", "EXTRACTED"),
            call("b", "a", "not-b.ts", "EXTRACTED"),
        ],
    }
    files = {
        "empty.py": b"",
        "b.ts": b"class C {}\r\n",
        "a.py": b"def f():\n    pass",
        "isolated.ts": b"function helper() {}",
    }
    basic, paths = build_file_graph(g, files, payloads=files)
    with_calls, reversed_paths = build_file_graph(
        {**g, "nodes": g["nodes"][::-1], "links": g["links"][::-1]},
        reversed(files),
        payloads=files,
        include_calls=True,
    )
    assert paths == reversed_paths == ("a.py", "b.ts", "empty.py", "isolated.ts")
    assert basic.edge_index.shape == (2, 0) and with_calls.edge_index.tolist() == [[0], [1]]
    langs = len(LANGUAGES)
    assert with_calls.num_nodes == 4 and torch.equal(basic.x, with_calls.x)
    assert basic.x[:, langs:].tolist() == [
        [len(files["a.py"]), 2, 1, 0],
        [len(files["b.ts"]), 1, 0, 1],
        [0, 0, 0, 0],
        [len(files["isolated.ts"]), 1, 1, 0],
    ]
    assert basic.x[:, :langs].argmax(1).tolist() == [
        LANGUAGES.index(language) for language in ("python", "typescript", "python", "typescript")
    ]
    scaler = FileFeatureScaler.fit([basic])
    heldout = basic.clone()
    heldout.x[0, langs] = 100_000
    transformed = scaler.transform(basic)
    heldout_scaled = scaler.transform(heldout)
    torch.testing.assert_close(transformed.x[:, langs:].mean(0), torch.zeros(4), atol=1e-6, rtol=0)
    torch.testing.assert_close(heldout_scaled.x[1:], transformed.x[1:])
    assert heldout_scaled.x[0, langs] > 5 and basic.x[0, langs] == len(files["a.py"])
