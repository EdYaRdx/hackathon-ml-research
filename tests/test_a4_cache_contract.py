"""Контракт новых кэшей: режим, состав батча и возобновление без Qwen."""

import json
import os
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from hackathon_ml import embedding_cache as cache
from hackathon_ml.embeddings import CONFIG, normalize, verify_model_files
from scripts import graph_a4_embeddings as module

ROOT = Path(__file__).resolve().parents[1]


class BatchSensitiveEncoder:
    """Имитирует зависимость FP16-вычислений от состава и позиции в батче."""

    def __init__(self, path, manifest_path, *, fail_on_call=None):
        self.model_identity = verify_model_files(Path(path), json.loads(Path(manifest_path).read_bytes()))
        self.fail_on_call = fail_on_call
        self.batches = []
        self.file_calls = 0
        self.load_seconds = 0
        self.torch = SimpleNamespace(
            cuda=SimpleNamespace(
                get_device_name=lambda n: "fixture",
                max_memory_allocated=lambda: 0,
                max_memory_reserved=lambda: 0,
            ),
            version=SimpleNamespace(cuda="fixture"),
        )

    def tokenize(self, text):
        number = int(text.split("=")[-1].strip()) if text.startswith("value =") else 1
        return [[10 * number + i] * (i + 1) for i in range(3)]

    def encode_chunks(self, chunks):
        self.batches.append([list(part) for part in chunks])
        if len(self.batches) == self.fail_on_call:
            raise RuntimeError("Прерывание батча")
        context = sum(sum(part) for part in chunks)
        values = []
        for position, part in enumerate(chunks):
            value = np.zeros(128, dtype=np.float32)
            value[:3] = [part[0] + 1, context + 1, position + 1]
            values.append(normalize(value))
        return np.stack(values)

    def encode(self, chunks):
        self.file_calls += 1
        return normalize(self.encode_chunks(chunks).mean(axis=0))


@pytest.fixture
def corpus(tmp_path, monkeypatch):
    model = tmp_path / "external-model"
    model.mkdir()
    hashes = {}
    for name in ["config.json", "tokenizer.json", "tokenizer_config.json", "model.safetensors"]:
        (model / name).write_bytes(name.encode())
        hashes[name] = module.sha(name.encode())
    manifest = tmp_path / "model-manifest.json"
    manifest.write_text(json.dumps({"config": CONFIG, "model_file_sha256": hashes}), encoding="utf-8")
    rows = []
    for number in range(6):
        source = tmp_path / f"source-{number}.py"
        source.write_text(f"value = {number}\n", encoding="utf-8")
        rows.append(
            dict(
                project_id=f"project-{number // 2}",
                position=number % 2,
                loho=True,
                path=str(source),
                content_sha256=module.sha(source.read_bytes()),
                status="ready",
            )
        )
    original = tmp_path / "original.json"
    original.write_text(json.dumps({"config": CONFIG, "files": rows}), encoding="utf-8")

    def workspace(name):
        local = tmp_path / name
        cache.prepare_cache(original, model, manifest, local)
        monkeypatch.setattr(module, "LOCAL", local)
        monkeypatch.setattr(module, "PUBLIC", local / "summaries")
        monkeypatch.setattr(module, "version", lambda name: "fixture")
        return local

    return SimpleNamespace(
        model=model,
        manifest=manifest,
        original=original,
        workspace=workspace,
        encoder=lambda **kw: BatchSensitiveEncoder(model, manifest, **kw),
    )


def matrices(local):
    values = {}
    for path in (local / "projects").glob("*.npz"):
        with np.load(path, allow_pickle=False) as record:
            values[path.name] = record["embeddings"].copy()
    return values


def same_matrices(first, second):
    assert first.keys() == second.keys()
    for name in first:
        np.testing.assert_array_equal(first[name], second[name])


@pytest.mark.parametrize("failed", [False, True])
def test_pilot_cannot_change_corpus_vectors(corpus, monkeypatch, failed):
    clean = corpus.workspace("clean")
    module.extract(corpus.encoder())
    expected = matrices(clean)
    tested = corpus.workspace("after-pilot")
    pilot = corpus.encoder()
    if failed:

        def stop(path, *args, **kwargs):
            raise OSError("Сбой сохранения пилота")

        with monkeypatch.context() as patch:
            patch.setattr(module.pd.DataFrame, "to_csv", stop)
            with pytest.raises(OSError, match="Сбой сохранения пилота"):
                module.pilot(pilot)
    else:
        module.pilot(pilot)
    assert not list((tested / "vectors").glob("*.npy"))
    module.extract(corpus.encoder())
    same_matrices(expected, matrices(tested))


def test_resume_preserves_full_batch_composition(corpus, monkeypatch):
    clean = corpus.workspace("clean")
    full = corpus.encoder()
    module.extract(full)
    expected = matrices(clean)
    resumed = corpus.workspace("resumed")
    real_save = module.save_chunk_cache
    writes = 0

    def interrupt(row, index, tokens, count, value, **kwargs):
        nonlocal writes
        real_save(row, index, tokens, count, value, **kwargs)
        writes += 1
        if writes == 3:
            raise RuntimeError("Прерывание записи фрагмента")

    with monkeypatch.context() as patch:
        patch.setattr(module, "save_chunk_cache", interrupt)
        with pytest.raises(RuntimeError, match="Прерывание записи"):
            module.extract(corpus.encoder())
    encoder = corpus.encoder()
    module.extract(encoder)
    assert encoder.batches == full.batches
    same_matrices(expected, matrices(resumed))


@pytest.mark.parametrize("damage", ["none", "missing", "corrupt", "foreign_batch"])
def test_completed_batches_and_checkpoint_integrity(corpus, monkeypatch, damage):
    clean = corpus.workspace("clean")
    full = corpus.encoder()
    module.extract(full)
    expected = matrices(clean)
    local = corpus.workspace("partial")
    save = module.save_chunk_cache
    written = []

    def interrupt(row, index, tokens, count, value, **context):
        save(row, index, tokens, count, value, **context)
        written.append(module.chunk_cache_path(row["key"], index))
        if len(written) == CONFIG["batch_size"] + 1:
            raise RuntimeError("Прерывание второго батча")

    with monkeypatch.context() as patch:
        patch.setattr(module, "save_chunk_cache", interrupt)
        with pytest.raises(RuntimeError, match="второго батча"):
            module.extract(corpus.encoder())
    if damage == "missing":
        written[0].unlink()
    elif damage == "corrupt":
        written[0].write_bytes(b"corrupt")
    elif damage == "foreign_batch":
        with np.load(written[0], allow_pickle=False) as record:
            value = record["vector"]
            info = json.loads(str(record["metadata"].item()))
        info["batch_sha256"] = "foreign"
        np.savez_compressed(written[0], vector=value, metadata=json.dumps(info))
    resumed = corpus.encoder()
    module.extract(resumed)
    assert resumed.batches == (full.batches[1:] if damage == "none" else full.batches)
    same_matrices(expected, matrices(local))
    assert not list((local / "chunks").rglob("*.npz"))


def test_existing_batch_plan_cannot_be_replaced_by_changed_tokenization(corpus):
    local = corpus.workspace("pinned-plan")
    module.extract(corpus.encoder())
    before = (local / "batch-plan.json").read_bytes()
    encoder = corpus.encoder()
    encoder.tokenize = lambda text: [[99]]
    with pytest.raises(ValueError, match="План батчей изменился"):
        module.extract(encoder)
    assert (local / "batch-plan.json").read_bytes() == before
    assert not encoder.batches


def test_missing_plan_is_not_automatically_recreated(corpus):
    local = corpus.workspace("lost-plan")
    module.extract(corpus.encoder())
    (local / "batch-plan.json").unlink()
    with pytest.raises(ValueError, match="автоматическое подтверждение запрещено"):
        module.extract(corpus.encoder())
    assert not (local / "batch-plan.json").exists()


def test_clean_v3_preserves_historical_full_pass_order_and_reduction(corpus, monkeypatch, tmp_path):
    historical = tmp_path / "historical"
    original = json.loads(corpus.original.read_bytes())
    for row in original["files"]:
        row["key"] = module.cache_key(row["content_sha256"])
    module.write_json(historical / "inventory.json", original)
    monkeypatch.setattr(module, "LOCAL", historical)
    monkeypatch.setattr(module, "PUBLIC", historical / "summaries")
    old_encoder = corpus.encoder()
    module.extract(old_encoder, historical=True)
    expected = matrices(historical)
    new = corpus.workspace("new")
    new_encoder = corpus.encoder()
    module.extract(new_encoder)
    assert new_encoder.batches == old_encoder.batches
    same_matrices(expected, matrices(new))


def test_empty_source_keeps_zero_row_and_unavailable_mask(corpus):
    original = json.loads(corpus.original.read_bytes())
    row = original["files"][0]
    Path(row["path"]).write_bytes(b"")
    row["content_sha256"] = module.sha(b"")
    corpus.original.write_text(json.dumps(original), encoding="utf-8")
    local = corpus.workspace("empty-source")
    encoder = corpus.encoder()
    module.extract(encoder)
    report = cache.verify_project_cache(local)
    assert report["files"] == 6 and report["success"] == 5
    path = local / "projects" / (module.sha(b"project-0") + ".npz")
    with np.load(path, allow_pickle=False) as record:
        assert not record["available"][0]
        assert np.all(record["embeddings"][0] == 0)
    assert encoder.file_calls == 0


@pytest.mark.parametrize("damage", ["missing", "corrupt", "metadata", "project", "plan"])
def test_partial_or_damaged_cache_is_rebuilt_or_rejected(corpus, damage):
    local = corpus.workspace("cache")
    module.extract(corpus.encoder())
    expected = matrices(local)
    vector = next((local / "vectors").glob("*.npy"))
    if damage == "missing":
        vector.unlink()
    elif damage == "corrupt":
        vector.write_bytes(b"corrupt")
    elif damage == "metadata":
        info = json.loads(vector.with_suffix(".json").read_bytes())
        info["batch_plan_sha256"] = "foreign"
        vector.with_suffix(".json").write_text(json.dumps(info))
    elif damage == "project":
        next((local / "projects").glob("*.npz")).write_bytes(b"corrupt")
    else:
        plan = local / "batch-plan.json"
        plan.write_bytes(b"{}")
        with pytest.raises(ValueError, match="план|План"):
            module.extract(corpus.encoder())
        return
    module.extract(corpus.encoder())
    same_matrices(expected, matrices(local))
    cache.verify_project_cache(local)


def test_project_assembly_cannot_fall_back_to_file_encoding(corpus, monkeypatch):
    local = corpus.workspace("read-only")
    original = module.atomic_write_json

    def lose_vector(path, payload):
        original(path, payload)
        if path.parent.name == "vectors":
            path.with_suffix(".npy").unlink()

    encoder = corpus.encoder()
    with monkeypatch.context() as patch:
        patch.setattr(module, "atomic_write_json", lose_vector)
        with pytest.raises(FileNotFoundError):
            module.extract(encoder)
    assert encoder.file_calls == 0
    assert not list((local / "projects").glob("*.npz"))


def test_new_recipe_rejects_old_format_and_file_encoding(corpus):
    local = corpus.workspace("new")
    inventory = json.loads((local / "inventory.json").read_bytes())
    assert inventory["cache_format"] == "a4-cache-v3"
    recipe = json.loads((local / "cache-recipe.json").read_bytes())
    recipe["format"] = "a4-cache-v2"
    with pytest.raises(ValueError, match="формат|Формат|v3"):
        cache.validate_cache_recipe(recipe)
    with pytest.raises((ValueError, FileNotFoundError)):
        cache.cached(corpus.encoder(), inventory["files"][0], local=local)
    assert not list((local / "vectors").glob("*.npy"))


def test_freeze_validates_project_cache_before_reading_old_datasets(corpus, monkeypatch, tmp_path):
    monkeypatch.syspath_prepend(str(ROOT / "experiments"))
    import graph_a4_study as study

    local = corpus.workspace("data/cache")
    module.extract(corpus.encoder())
    next((local / "projects").glob("*.npz")).write_bytes(b"corrupt")
    monkeypatch.setattr(study, "ROOT", tmp_path)
    monkeypatch.setattr(study, "LOCAL", local)
    monkeypatch.setattr(study, "PUBLIC", local / "study-results")
    monkeypatch.setattr(sys, "argv", ["study", "--freeze", "--local", str(local)])
    study.load_inputs.cache_clear()
    try:
        with pytest.raises(ValueError):
            study.main()
        assert not (local / "study-plan.json").exists()
    finally:
        study.load_inputs.cache_clear()


@pytest.mark.integration
def test_vector_check_cli_reads_v3_without_encoding(corpus, tmp_path):
    local = corpus.workspace("checked")
    module.extract(corpus.encoder())
    env = {**os.environ, "PYTHONUTF8": "1", "PYTHONPATH": str(ROOT / "src")}
    result = subprocess.run(
        [sys.executable, "-B", str(ROOT / "scripts/graph_a4_check_vectors.py"), "--workspace", str(local)],
        cwd=tmp_path,
        env=env,
        capture_output=True,
        text=True,
        encoding="utf-8",
        timeout=60,
    )
    assert result.returncode == 0, result.stdout + result.stderr
    assert json.loads(result.stdout)["files"] == 6


def test_verification_does_not_create_a_missing_vector_directory(corpus):
    local = corpus.workspace("read-only-check")
    module.extract(corpus.encoder())
    directory = local / "vectors"
    for path in directory.iterdir():
        path.unlink()
    directory.rmdir()
    with pytest.raises(FileNotFoundError):
        cache.verify_project_cache(local)
    assert not directory.exists()


@pytest.mark.integration
def test_prepare_pilot_cli_uses_explicit_external_model(corpus, tmp_path):
    project = tmp_path / "checkout"
    workspace = project / "data/run"
    harness = """
import importlib.util,sys
from pathlib import Path
from test_a4_cache_contract import BatchSensitiveEncoder
spec=importlib.util.spec_from_file_location('cli_fixture',sys.argv[1])
m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m)
m.ROOT=Path(sys.argv[2]);m.Encoder=BatchSensitiveEncoder
m.version=lambda name: "fixture"
sys.argv=[sys.argv[1],*sys.argv[3:]]
m.main()
"""
    env = {
        **os.environ,
        "PYTHONUTF8": "1",
        "PYTHONPATH": os.pathsep.join(str(p) for p in (ROOT, ROOT / "src", ROOT / "tests")),
    }
    common = [
        "--workspace",
        str(workspace),
        "--model",
        str(corpus.model),
        "--model-manifest",
        str(corpus.manifest),
    ]
    for mode in ["prepare", "pilot"]:
        args = [
            sys.executable,
            "-B",
            "-c",
            harness,
            str(ROOT / "scripts/graph_a4_embeddings.py"),
            str(project),
            mode,
            *common,
        ]
        if mode == "prepare":
            args += ["--inventory", str(corpus.original)]
        result = subprocess.run(
            args, cwd=tmp_path, env=env, capture_output=True, text=True, encoding="utf-8", timeout=90
        )
        assert result.returncode == 0, result.stdout + result.stderr
    metrics = json.loads((workspace / "pilot/pilot.json").read_bytes())
    assert metrics["model_file_sha256"] == json.loads(corpus.manifest.read_bytes())["model_file_sha256"]
    assert not (workspace / "model").exists()
    assert not list((workspace / "vectors").glob("*.npy"))
