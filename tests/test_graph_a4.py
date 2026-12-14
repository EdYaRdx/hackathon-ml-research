"""Проверки подготовки эмбеддингов и сопоставимости графовых входов A4."""

import sys
from pathlib import Path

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
    text, info = clean_text(
        b"# First place at a hackathon\ndef compute(x):\n    return x * 2\n# prize winner\n"
    )
    assert text == "def compute(x):\n    return x * 2\n"
    assert info["removed_lines"] == 2
    assert 0 < info["retained_char_fraction"] < 1
    assert clean_text(b"")[1]["status"] == "empty_after_filter"
    assert clean_text(b"\xff")[1]["status"] == "invalid_utf8"
    assert clean_text(b"# winner")[1]["status"] == "empty_after_filter"


def test_normalization_rejects_missing_or_invalid_vectors():
    np.testing.assert_allclose(normalize(np.array([3.0, 4.0])), [0.6, 0.8])
    for values in ([0.0, 0.0], [np.nan, 1.0], [np.inf, 1.0]):
        with pytest.raises(ValueError):
            normalize(np.array(values))


def test_empty_file_is_not_encoded_or_cached_as_success(tmp_path, monkeypatch):
    import graph_a4_embeddings as module

    monkeypatch.setattr(module, "LOCAL", tmp_path)
    path = tmp_path / "empty.py"
    path.write_bytes(b"")
    import json

    from graph_a4_embeddings import CONFIG

    content_hash = sha(b"")
    key = sha((content_hash + json.dumps(CONFIG, sort_keys=True)).encode())
    row = {"key": key, "path": str(path), "content_sha256": content_hash}
    vector, info = module.cached(None, row, historical=True)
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
        module.cached(None, {"key": "broken"}, historical=True)


def test_cache_reuses_only_matching_configuration(tmp_path, monkeypatch):
    import graph_a4_embeddings as module

    monkeypatch.setattr(module, "LOCAL", tmp_path)
    path = tmp_path / "sample.py"
    path.write_bytes(b"return 1\n")
    import json

    from graph_a4_embeddings import CONFIG

    content_hash = sha(path.read_bytes())
    key = sha((content_hash + json.dumps(CONFIG, sort_keys=True)).encode())
    row = {"key": key, "path": str(path), "content_sha256": content_hash}

    class FakeEncoder:
        def tokenize(self, text):
            return [[1, 2]]

        def encode(self, chunks):
            return normalize(np.ones(128))

    first, info = module.cached(FakeEncoder(), row, historical=True)
    second, reused = module.cached(None, row, historical=True)
    np.testing.assert_array_equal(first, second)
    assert not info["cache_hit"] and reused["cache_hit"]
    meta = tmp_path / "vectors" / f"{key}.json"
    legacy = module.read_json(meta)
    legacy.pop("vector_sha256")
    module.write_json(meta, legacy)
    _, legacy_read = module.cached(None, row, historical=True)
    assert legacy_read["cache_hit"] and "vector_sha256" not in module.read_json(meta)
    path.write_bytes(b"return 2\n")
    with pytest.raises(ValueError, match="изменился после аудита"):
        module.cached(None, row, historical=True)
    path.write_bytes(b"return 1\n")
    changed = module.read_json(meta)
    changed["config_sha256"] = "different"
    module.write_json(meta, changed)
    with pytest.raises(ValueError):
        module.cached(None, row, historical=True)


def test_file_mean_weights_the_last_short_chunk_by_tokens():
    from graph_a4_embeddings import Encoder

    encoder = Encoder.__new__(Encoder)
    encoder.encode_chunks = lambda chunks: np.array([[1.0, 0.0], [0.0, 1.0]])
    vector = encoder.encode([[10, 11], [12]])
    np.testing.assert_allclose(vector, normalize(np.array([2.0, 1.0])))


def _extract_fixture(tmp_path, monkeypatch, *, text=b"x"):
    import json
    import types

    import graph_a4_embeddings as module

    local, public = tmp_path / "local", tmp_path / "public"
    monkeypatch.setattr(module, "LOCAL", local)
    monkeypatch.setattr(module, "PUBLIC", public)
    source = tmp_path / "sample.py"
    source.write_bytes(text)
    content_hash = sha(text)
    row = {
        "key": sha((content_hash + json.dumps(module.CONFIG, sort_keys=True)).encode()),
        "content_sha256": content_hash,
        "path": str(source),
        "status": "ready",
        "project_id": "project-one",
        "position": 0,
        "loho": True,
        "removed_lines": 0,
        "retained_char_fraction": 1.0,
    }
    module.write_json(local / "inventory.json", {"config": module.CONFIG, "files": [row]})

    class FakeEncoder:
        def __init__(self, fail_on_call=None):
            self.calls = 0
            self.computed_chunks = 0
            self.fail_on_call = fail_on_call
            self.torch = types.SimpleNamespace(
                cuda=types.SimpleNamespace(max_memory_allocated=lambda: 0, max_memory_reserved=lambda: 0)
            )

        def tokenize(self, cleaned):
            return [[index] * min(module.CONFIG["chunk_tokens"], 10) for index in range(35)]

        def encode_chunks(self, chunks):
            self.calls += 1
            if self.calls == self.fail_on_call:
                raise RuntimeError("simulated interruption")
            self.computed_chunks += len(chunks)
            return np.eye(module.CONFIG["dimension"], dtype=np.float32)[[part[0] for part in chunks]]

    return module, local, row, FakeEncoder


def test_extract_resumes_chunk_checkpoints_after_interruption(tmp_path, monkeypatch):
    module, local, row, FakeEncoder = _extract_fixture(tmp_path, monkeypatch)
    interrupted = FakeEncoder(fail_on_call=2)
    with pytest.raises(RuntimeError, match="simulated interruption"):
        module.extract(interrupted, historical=True)

    checkpoint_dir = local / "chunks" / row["key"]
    done = module.CONFIG["batch_size"]
    assert len(list(checkpoint_dir.glob("*.npz"))) == done
    assert not (local / "vectors" / f"{row['key']}.npy").exists()

    resumed = FakeEncoder()
    module.extract(resumed, historical=True)
    assert resumed.computed_chunks == 35 - done
    vector, info = module.cached(None, row, historical=True)
    assert info["cache_hit"] and vector.shape == (128,)
    np.testing.assert_allclose(vector, normalize(np.r_[np.ones(35), np.zeros(93)]))
    assert not list(checkpoint_dir.glob("*.npz"))

    again = FakeEncoder()
    module.extract(again, historical=True)
    assert again.calls == 0
    assert again.computed_chunks == 0


def test_extract_discards_corrupt_checkpoint_and_rebuilds_vector(tmp_path, monkeypatch):
    module, local, row, FakeEncoder = _extract_fixture(tmp_path, monkeypatch)
    interrupted = FakeEncoder(fail_on_call=2)
    with pytest.raises(RuntimeError, match="simulated interruption"):
        module.extract(interrupted, historical=True)

    corrupt_path = module.chunk_cache_path(row["key"], 0)
    corrupt_path.write_bytes(b"not a numpy file")
    resumed = FakeEncoder()
    module.extract(resumed, historical=True)
    assert resumed.computed_chunks == 35 - module.CONFIG["batch_size"] + 1
    vector, info = module.cached(None, row, historical=True)
    assert info["cache_hit"] and np.isfinite(vector).all()
    assert not list((local / "chunks" / row["key"]).glob("*.npz"))
    assert np.load(local / "vectors" / f"{row['key']}.npy", allow_pickle=False).shape == (128,)


def test_extract_rebuilds_corrupt_final_vector_record(tmp_path, monkeypatch):
    module, local, row, FakeEncoder = _extract_fixture(tmp_path, monkeypatch)
    first = FakeEncoder()
    module.extract(first, historical=True)
    assert first.computed_chunks == 35

    vector_path = local / "vectors" / f"{row['key']}.npy"
    vector_path.write_bytes(b"corrupt final record")
    resumed = FakeEncoder()
    module.extract(resumed, historical=True)
    assert resumed.computed_chunks == 35
    vector, info = module.cached(None, row, historical=True)
    assert info["cache_hit"] and vector.shape == (128,)


def test_extract_interrupted_during_final_publish(tmp_path, monkeypatch):
    module, local, row, FakeEncoder = _extract_fixture(tmp_path, monkeypatch)
    with monkeypatch.context() as patch:

        def stop(path, info):
            raise KeyboardInterrupt

        patch.setattr(module, "atomic_write_json", stop)
        with pytest.raises(KeyboardInterrupt):
            module.extract(FakeEncoder(), historical=True)
    assert (local / "vectors" / (row["key"] + ".npy")).exists()
    assert not (local / "vectors" / (row["key"] + ".json")).exists()
    resumed = FakeEncoder()
    module.extract(resumed, historical=True)
    assert resumed.calls == 0
    _, meta = module.cached(None, row, historical=True)
    assert meta["cache_hit"] and meta["chunks"] == 35


def test_batch_change_isolates_cache_and_repeated_nodes(tmp_path, monkeypatch):
    module, local, row, FakeEncoder = _extract_fixture(tmp_path, monkeypatch)
    module.write_json(
        local / "inventory.json", {"config": module.CONFIG, "files": [row, dict(row, position=1)]}
    )
    first = FakeEncoder()
    module.extract(first, historical=True)
    assert first.computed_chunks == 35
    path = local / "vectors" / (row["key"] + ".npy")
    original = path.read_bytes()
    monkeypatch.setitem(module.CONFIG, "batch_size", 32)
    with pytest.raises(ValueError, match="конфигурации"):
        module.extract(FakeEncoder(), historical=True)
    with pytest.raises(ValueError, match="Ключ"):
        module.cached(None, row, historical=True)
    assert path.read_bytes() == original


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

    frame = pd.DataFrame(
        {
            "is_winner": [False, True, False, True],
            "technology_tags": [("python",)] * 4,
            "technology_count": [1] * 4,
            **{k: [1.0] * 4 for k in METADATA_FEATURES},
        },
        index=list("abcd"),
    )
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
    assert torch.equal(
        inputs.graphs["a"].x[:, -4:], torch.tensor([[10.0, 2.0, 1.0, 0.0], [20.0, 4.0, 1.0, 0.0]])
    )
    with pytest.raises(ValueError):
        assess(pd.concat([scored, scored.iloc[:1]]), [spec])
    changed = scored.copy()
    changed.loc[0, "project_id"] = "unexpected_id"
    with pytest.raises(ValueError):
        assess(changed, [spec])
