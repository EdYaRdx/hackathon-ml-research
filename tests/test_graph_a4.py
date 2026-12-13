"""Проверки подготовки эмбеддингов и сопоставимости графовых входов A4."""

from pathlib import Path
import sys

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from graph_a4_embeddings import chunk_ids, clean_text, normalize, sha


def test_chunks_preserve_all_tokens_once():
    tokens = list(range(1031))
    chunks = chunk_ids(tokens)
    assert list(map(len, chunks)) == [512, 512, 7]
    assert [token for chunk in chunks for token in chunk] == tokens
    assert chunk_ids([]) == []
    with pytest.raises(ValueError):
        chunk_ids(tokens, 0)


def test_result_lines_are_removed_without_labels():
    text, info = clean_text(b"# First place at a hackathon\ndef compute(x):\n    return x * 2\n# prize winner\n")
    assert text == "def compute(x):\n    return x * 2\n"
    assert info["removed_lines"] == 2
    assert 0 < info["retained_char_fraction"] < 1
    assert clean_text(b"")[1]["status"] == "empty_after_filter"
    assert clean_text(b"\xff")[1]["status"] == "invalid_utf8"
    assert clean_text(b"# winner")[1]["status"] == "empty_after_filter"


def test_normalization_rejects_missing_or_invalid_vectors():
    np.testing.assert_allclose(normalize(np.array([3., 4.])), [.6, .8])
    for values in ([0., 0.], [np.nan, 1.], [np.inf, 1.]):
        with pytest.raises(ValueError):
            normalize(np.array(values))


def test_empty_file_is_not_encoded_or_cached_as_success(tmp_path, monkeypatch):
    import graph_a4_embeddings as module

    monkeypatch.setattr(module, "LOCAL", tmp_path)
    path = tmp_path / "empty.py"
    path.write_bytes(b"")
    row = {"key": "empty", "path": str(path), "content_sha256": sha(b"")}
    vector, info = module.cached(None, row)
    assert vector is None and info["status"] == "empty_after_filter"
    assert info["processed_fraction"] == 0
    assert not list((tmp_path / "vectors").glob("*.npy"))


def test_cache_is_checked_before_reuse(tmp_path, monkeypatch):
    import graph_a4_embeddings as module

    monkeypatch.setattr(module, "LOCAL", tmp_path)
    directory = tmp_path / "vectors"
    directory.mkdir()
    np.save(directory / "broken.npy", np.zeros(128, dtype=np.float32))
    module.write_json(directory / "broken.json", {"status": "success"})
    with pytest.raises(ValueError):
        module.cached(None, {"key": "broken"})


def test_cache_reuses_only_matching_configuration(tmp_path, monkeypatch):
    import graph_a4_embeddings as module

    monkeypatch.setattr(module, "LOCAL", tmp_path)
    path = tmp_path / "sample.py"
    path.write_bytes(b"return 1\n")
    row = {"key": "sample", "path": str(path), "content_sha256": sha(path.read_bytes())}

    class FakeEncoder:
        def tokenize(self, text):
            return [[1, 2]]

        def encode(self, chunks):
            return normalize(np.ones(128))

    first, info = module.cached(FakeEncoder(), row)
    second, reused = module.cached(None, row)
    np.testing.assert_array_equal(first, second)
    assert not info["cache_hit"] and reused["cache_hit"]
    meta = tmp_path / "vectors/sample.json"
    changed = module.read_json(meta)
    changed["config_sha256"] = "different"
    module.write_json(meta, changed)
    with pytest.raises(ValueError):
        module.cached(None, row)


def test_file_mean_weights_the_last_short_chunk_by_tokens():
    from graph_a4_embeddings import Encoder

    encoder = Encoder.__new__(Encoder)
    encoder.encode_chunks = lambda chunks: np.array([[1., 0.], [0., 1.]])
    vector = encoder.encode([[10, 11], [12]])
    np.testing.assert_allclose(vector, normalize(np.array([2., 1.])))


def test_quality_masks_distinguish_unknown_empty_graphs():
    torch = pytest.importorskip("torch")
    pytest.importorskip("torch_geometric")
    from torch_geometric.data import Data

    sys.path.insert(0, str(ROOT / "experiments"))
    from graph_a4_study import enrich, paired_models

    graph = Data(x=torch.ones(2, 19), edge_index=torch.empty((2, 0), dtype=torch.long), num_nodes=2)
    semantic = {"known": np.ones((2, 128), dtype=np.float32), "unknown": np.ones((2, 128), dtype=np.float32)}
    quality = {key: np.ones((2, 7), dtype=np.float32) for key in semantic}
    quality["unknown"][:, -1] = 0
    enriched = enrich([graph, graph], ["known", "unknown"], semantic, quality, True, True)
    assert enriched[0].x.shape == (2, 154)
    assert torch.equal(enriched[0].x[:, :19], graph.x)
    assert not torch.equal(enriched[0].x, enriched[1].x)
    assert all(g.edge_index.shape == (2, 0) for g in enriched)
    gin, pooling = paired_models(7, 154, 3)
    assert sum(p.numel() for p in gin.parameters()) == sum(p.numel() for p in pooling.parameters())
    for a, b in zip(gin.first.nn.parameters(), pooling.first.parameters(), strict=True):
        assert torch.equal(a, b)
    for a, b in zip(gin.second.nn.parameters(), pooling.second.parameters(), strict=True):
        assert torch.equal(a, b)
    for a, b in zip(gin.output.parameters(), pooling.output.parameters(), strict=True):
        assert torch.equal(a, b)
    # Без наблюдаемых рёбер при одинаковых весах обе модели вычисляют одно и то же.
    for g in enriched:
        g.tabular = torch.ones(1, 3)
        torch.testing.assert_close(gin(g), pooling(g))


def test_study_pipeline_on_synthetic_train_test():
    """Проверяет полный сценарий на искусственных данных, а не качество модели."""
    torch = pytest.importorskip("torch")
    pytest.importorskip("torch_geometric")
    import pandas as pd

    sys.path.insert(0, str(ROOT / "experiments"))
    from graph_a3_study import fold, graph_inputs, prediction_frame
    from graph_a4_study import assess, run_fold
    from hackathon_ml.features.metadata import METADATA_FEATURES

    frame = pd.DataFrame({"is_winner": [False, True, False, True],
                          "technology_tags": [("python",)] * 4, "technology_count": [1] * 4,
                          **{k: [1.] * 4 for k in METADATA_FEATURES}}, index=list("abcd"))
    nodes = [[".py", 10, 2, 1, 0], [".py", 20, 4, 1, 0]]
    rows = {pid: {"projection": {"nodes": nodes, "edges": [[0, 1]]}} for pid in frame.index}
    inputs = graph_inputs(frame, rows)
    semantics = {pid: np.full((2, 128), 1 / np.sqrt(128), dtype=np.float32) for pid in frame.index}
    quality = {pid: np.ones((2, 7), dtype=np.float32) for pid in frame.index}
    project_q = {pid: q.mean(axis=0) for pid, q in quality.items()}
    means = {pid: e.mean(axis=0) for pid, e in semantics.items()}
    spec = fold("synthetic", list("ab"), list("cd"))
    raw, fits = [], []
    torch.set_num_threads(1)
    run_fold(inputs, spec, semantics, quality, project_q, means, raw, fits, stage="classical")
    summary, *_ = assess(prediction_frame(raw), [spec], classical_only=True)
    assert len(summary) == 6
    run_fold(inputs, spec, semantics, quality, project_q, means, raw, fits, stage="neural")
    scored = prediction_frame(raw)
    summary, *_ = assess(scored, [spec])
    assert len(summary) == 16 and len(fits) == 36
    assert (summary.test_projects == 2).all()
    assert torch.equal(inputs.graphs["a"].x[:, -4:], torch.tensor([[10., 2., 1., 0.], [20., 4., 1., 0.]]))
    with pytest.raises(ValueError):
        assess(pd.concat([scored, scored.iloc[:1]]), [spec])
    changed = scored.copy()
    changed.loc[0, "project_id"] = "unexpected_id"
    with pytest.raises(ValueError):
        assess(changed, [spec])
