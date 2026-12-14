"""Регрессии полноты прогнозов, версий рецептов и проверок без GPU и сети."""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT / "experiments"))

import graph_a4_embeddings as embeddings
from experiment_recipe import DEPENDENCIES, build_recipe, validate_recipe
from graph_exploratory_results import validate_predictions, write_results


def prediction_fixture():
    labels = pd.Series([0, 1, 0, 1], index=list("abcd"))
    folds = [
        {"heldout_event": "one", "train_ids": list("cd"), "test_ids": list("ab")},
        {"heldout_event": "two", "train_ids": list("ab"), "test_ids": list("cd")},
    ]
    runs = {"dummy": ("fixed",), "gin": ("7", "17", "29"), "gin_test_no_edges": ("7", "17", "29")}
    rows = []
    for model, seeds in runs.items():
        for seed in seeds:
            for fold in folds:
                for split in ("train", "test"):
                    if model == "gin_test_no_edges" and split == "train":
                        continue
                    for pid in fold[f"{split}_ids"]:
                        y = int(labels[pid])
                        rows.append(
                            (
                                model,
                                fold["heldout_event"],
                                seed,
                                split,
                                pid,
                                y,
                                0.25 if model == "dummy" else 0.2 + 0.5 * y,
                            )
                        )
    frame = pd.DataFrame(rows, columns=["model", "event", "seed", "split", "project_id", "label", "score"])
    return frame, folds, labels, runs


def validate(raw, folds, labels, runs):
    validate_predictions(raw, folds, labels, runs, test_only=("gin_test_no_edges",))


@pytest.mark.parametrize("missing", ["seed", "model", "fold", "split", "diagnostic"])
def test_missing_prediction_groups_are_rejected(missing):
    raw, folds, labels, runs = prediction_fixture()
    validate(raw, folds, labels, runs)
    masks = {
        "seed": (raw.model == "gin") & (raw.seed == "17"),
        "model": raw.model == "gin",
        "fold": raw.event == "two",
        "split": raw.split == "train",
        "diagnostic": raw.model == "gin_test_no_edges",
    }
    with pytest.raises(ValueError, match="Неполный набор групп"):
        validate(raw.loc[~masks[missing]], folds, labels, runs)


@pytest.mark.parametrize("damage", ["duplicate", "id", "label", "extra_seed", "score", "extra_split"])
def test_prediction_identity_and_values_are_checked(damage):
    raw, folds, labels, runs = prediction_fixture()
    if damage == "duplicate":
        raw = pd.concat([raw, raw.iloc[:1]], ignore_index=True)
    elif damage == "id":
        raw.loc[0, "project_id"] = "foreign"
    elif damage == "label":
        raw.loc[0, "label"] = 1 - raw.loc[0, "label"]
    elif damage == "extra_seed":
        raw.loc[0, "seed"] = "unexpected"
    elif damage == "score":
        raw.loc[0, "score"] = np.inf
    else:
        raw.loc[0, "split"] = "validation"
    with pytest.raises(ValueError):
        validate(raw, folds, labels, runs)


def test_historical_predictions_keep_defined_aggregates(tmp_path):
    """Исторический формат строк сохраняет AP, ансамблирование и бинарные метрики."""
    raw, folds, labels, runs = prediction_fixture()
    with patch("graph_exploratory_results.learning_plot"):
        write_results(
            tmp_path,
            raw,
            pd.DataFrame(),
            pd.DataFrame(),
            0.5,
            folds=folds,
            labels=labels,
            expected_runs=runs,
            test_only=("gin_test_no_edges",),
        )
    summary = pd.read_csv(tmp_path / "summary.csv").set_index("model")
    assert summary.loc["dummy", "macro_test_ap"] == 0.5
    assert summary.loc["dummy", "macro_train_ap"] == 0.5
    assert summary.loc["gin", "macro_test_ap"] == 1
    assert summary.loc["gin", "macro_train_ap"] == 1
    assert summary.loc["gin", "runs"] == 3
    folds_csv = pd.read_csv(tmp_path / "fold_metrics.csv")
    assert folds_csv.loc[folds_csv.model == "gin", "f1"].eq(1).all()
    assert folds_csv.loc[folds_csv.model == "dummy", "f1"].eq(0).all()


@pytest.mark.parametrize("stage", ["D", "D2", "A3", "A4"])
def test_imported_dependency_changes_recipe(tmp_path, stage):
    for relative in DEPENDENCIES[stage]:
        path = tmp_path / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(relative, encoding="utf-8")
    plan = {"computational_recipe": build_recipe(stage, tmp_path)}
    validate_recipe(plan, stage, root=tmp_path)
    (tmp_path / "src/hackathon_ml/gnn.py").write_text("changed", encoding="utf-8")
    with pytest.raises(ValueError, match="вычислительные зависимости"):
        validate_recipe(plan, stage, root=tmp_path)


@pytest.mark.parametrize(
    "stage,path",
    [
        ("D", "results/graph_exploratory/run.json"),
        ("D2", "results/graph_d2/symbols/run.json"),
        ("A3", "results/graph_a3/protocol.json"),
        ("A4", "results/graph_a4/protocol.json"),
    ],
)
def test_historical_recipes_require_explicit_mode(stage, path):
    plan = json.loads((ROOT / path).read_bytes())
    before = json.dumps(plan, sort_keys=True)
    with pytest.raises(ValueError, match="Исторический рецепт"):
        validate_recipe(plan, stage)
    with pytest.warns(RuntimeWarning, match="не подтверждён"):
        validate_recipe(plan, stage, historical=True)
    assert json.dumps(plan, sort_keys=True) == before
    assert "computational_recipe" not in plan
    with pytest.raises(ValueError, match="историческом режиме"):
        validate_recipe({"computational_recipe": build_recipe(stage)}, stage, historical=True)


def model_fixture(tmp_path):
    model = tmp_path / "model"
    model.mkdir()
    files = {}
    for name in ("config.json", "tokenizer.json", "tokenizer_config.json", "model.safetensors"):
        payload = name.encode()
        (model / name).write_bytes(payload)
        files[name] = embeddings.sha(payload)
    manifest = {"config": embeddings.CONFIG.copy(), "model_file_sha256": files}
    path = tmp_path / "model-manifest.json"
    path.write_text(json.dumps(manifest), encoding="utf-8")
    return model, manifest, path


@pytest.mark.parametrize("damage", ["weights", "tokenizer", "missing", "extra", "revision"])
def test_model_files_must_match_declared_manifest(tmp_path, damage):
    model, manifest, _ = model_fixture(tmp_path)
    identity = embeddings.verify_model_files(model, manifest)
    assert identity["files"] == manifest["model_file_sha256"]
    if damage == "weights":
        (model / "model.safetensors").write_bytes(b"other weights")
    elif damage == "tokenizer":
        (model / "tokenizer.json").write_bytes(b"other tokenizer")
    elif damage == "missing":
        (model / "config.json").unlink()
    elif damage == "extra":
        (model / "extra.safetensors").write_bytes(b"extra")
    else:
        manifest["config"]["revision"] = "different"
    with pytest.raises(ValueError):
        embeddings.verify_model_files(model, manifest)


def test_new_cache_is_separate_and_binds_preprocessing(tmp_path, monkeypatch):
    model, manifest, manifest_path = model_fixture(tmp_path)
    source = tmp_path / "source.py"
    source.write_bytes(b"return 1\n")
    content = embeddings.sha(source.read_bytes())
    row = {
        "project_id": "one",
        "position": 0,
        "path": str(source),
        "status": "ready",
        "loho": True,
        "content_sha256": content,
        "key": embeddings.cache_key(content),
    }
    old = tmp_path / "historical.json"
    old.write_text(json.dumps({"config": embeddings.CONFIG, "files": [row]}), encoding="utf-8")
    before = old.read_bytes()
    new = tmp_path / "new"
    embeddings.prepare_cache(old, model, manifest_path, new)
    monkeypatch.setattr(embeddings, "LOCAL", new)
    inventory = embeddings.read_json(new / "inventory.json")
    embeddings.validate_inventory(inventory, historical=False)
    assert inventory["historical_code_identity"] == "unconfirmed"
    assert inventory["files"][0]["key"] != row["key"]
    assert old.read_bytes() == before
    assert not (new / "vectors").exists()
    with pytest.raises(FileExistsError):
        embeddings.prepare_cache(old, model, manifest_path, new)
    with pytest.raises(ValueError, match="Исторический кэш"):
        embeddings.cached(None, row)
    monkeypatch.setitem(embeddings.CONFIG, "redaction", "new-text-processing")
    with pytest.raises(ValueError, match="конфигурации|обработка текста|Конфигурация"):
        embeddings.validate_inventory(inventory, historical=False)


def test_new_cache_extracts_and_checks_vectors_without_gpu(tmp_path, monkeypatch):
    """Новые ключи не меняют полный порядок батчей и проверку строк матрицы."""
    from types import SimpleNamespace

    model, manifest, manifest_path = model_fixture(tmp_path)
    rows = []
    for number in range(1, 9):
        source = tmp_path / f"source-{number}.py"
        source.write_bytes(f"return {number}\n".encode())
        content = embeddings.sha(source.read_bytes())
        rows.append(
            {
                "project_id": "one" if number == 1 else f"project-{number}",
                "position": 0,
                "path": str(source),
                "status": "ready",
                "loho": True,
                "content_sha256": content,
                "key": embeddings.cache_key(content),
            }
        )
    old = tmp_path / "old-inventory.json"
    old.write_text(json.dumps({"config": embeddings.CONFIG, "files": rows}), encoding="utf-8")
    local = tmp_path / "new"
    embeddings.prepare_cache(old, model, manifest_path, local)
    monkeypatch.setattr(embeddings, "LOCAL", local)
    monkeypatch.setattr(embeddings, "PUBLIC", local / "summaries")

    class FakeEncoder:
        model_identity = embeddings.verify_model_files(model, manifest)
        torch = SimpleNamespace(
            cuda=SimpleNamespace(max_memory_allocated=lambda: 0, max_memory_reserved=lambda: 0)
        )

        def __init__(self):
            self.received = []

        def tokenize(self, text):
            return [[int(text.split()[1])] * 2]

        def encode_chunks(self, chunks):
            self.received.extend(part[0] for part in chunks)
            return np.stack([embeddings.normalize(np.ones(128)) for _ in chunks])

    encoder = FakeEncoder()
    embeddings.extract(encoder)
    expected_order = [
        int(Path(row["path"]).read_text().split()[1]) for row in sorted(rows, key=lambda row: row["key"])
    ]
    assert encoder.received == expected_order
    row = embeddings.read_json(local / "inventory.json")["files"][0]
    vector, info = embeddings.cached(None, row)
    assert info["cache_hit"] and info["config_sha256"] == row["cache_recipe_sha256"]
    with np.load(local / "projects" / (embeddings.sha(b"one") + ".npz"), allow_pickle=False) as data:
        assert data["file_keys"].tolist() == [row["key"]]
        np.testing.assert_array_equal(data["embeddings"][0], vector)
    meta = local / "vectors" / (row["key"] + ".json")
    changed = embeddings.read_json(meta)
    changed.pop("vector_sha256")
    embeddings.write_json(meta, changed)
    with pytest.raises(ValueError, match="контрольная сумма"):
        embeddings.cached(None, row)
    assert "vector_sha256" not in embeddings.read_json(meta)


@pytest.mark.parametrize("transfer", [False, True])
def test_historical_a3_hash_mismatch_remains_an_error(tmp_path, monkeypatch, transfer):
    monkeypatch.setattr(embeddings, "ROOT", tmp_path)
    manifest_path = tmp_path / "data/graph_a3/engineering-v1/manifest.json"
    embeddings.write_json(manifest_path, {"rows": []})
    plan_path = tmp_path / "data/graph_a3/plan-v1.json"
    embeddings.write_json(
        plan_path,
        {
            "inputs_sha256": {"manifest": embeddings.sha(manifest_path.read_bytes())},
            "implementation_sha256": "a0b08ae92c293d2d06d2ee2aedd90285733fb1802c6653bfee89713c4cafbfc0",
        },
    )
    embeddings.write_json(
        tmp_path / "results/graph_a3/model_run.json", {"plan_sha256": embeddings.sha(plan_path.read_bytes())}
    )
    source = tmp_path / "experiments/graph_a3_study.py"
    source.parent.mkdir()
    source.write_bytes(b"different implementation\n")
    with pytest.raises(ValueError, match="реализация A3 изменена"):
        embeddings.audit(tmp_path / "cache", transfer=transfer)


def test_cli_cannot_freeze_a_new_historical_recipe(tmp_path):
    for script, args in [
        (
            "experiments/graph_exploratory.py",
            ["--protocol", "--a1", "--source", "--analytical", "--cache", "--plan"],
        ),
        ("experiments/graph_d2.py", ["--protocol", "--a1", "--source", "--analytical", "--cache", "--plan"]),
        ("experiments/graph_a3_study.py", ["--manifest", "--previous", "--source", "--analytical", "--plan"]),
    ]:
        # Разбор аргументов проверяется в текущем процессе; данные не открываются.
        import runpy

        namespace = runpy.run_path(str(ROOT / script))
        argv = [script] + (["symbols"] if "graph_d2" in script else [])
        argv += [item for key in args for item in (key, str(tmp_path / "absent"))]
        with patch.object(sys, "argv", [*argv, "--freeze", "--historical-recipe"]):
            with pytest.raises(SystemExit) as error:
                namespace["main"]()
            assert error.value.code == 2


def test_guards_work_with_python_optimization(tmp_path):
    """Подпроцесс -O проверяет исполняемые функции, а не assert самого pytest."""
    code = r"""
from contextlib import nullcontext
from pathlib import Path
import sys
import pandas as pd
import torch
from torch_geometric.data import Data
import graph_a4_checks as checks
import graph_a4_check_vectors as vectors
import graphify_symbol_pyg as symbols
import check_baseline_reproducibility as baseline
import regularization_study as regularization

def rejected(function):
    try:
        function()
    except ValueError:
        return
    raise SystemExit("Проверка отключилась при -O")

frame = pd.DataFrame([dict(event="e", model="m", seed="7", split="test", project_id="a", label=1, score=.5)])
rejected(lambda: checks.compare(frame, frame.assign(project_id="b")))
vectors.read_json = lambda path: {"config": {}}
rejected(lambda: vectors.verify(historical=True))
graph = {"graph": {"graphify_version": "0.9.129", "schema_version": 1}, "directed": True, "nodes": [], "links": []}
rejected(lambda: symbols.symbol_graph(graph, [], Data(x=torch.empty(0, 19), num_nodes=0)))
root = Path(sys.argv[1])
saved = root / "results/baseline"
saved.mkdir(parents=True)
(saved / "sample.csv").write_text("x\n1\n")
baseline.ROOT = root
baseline.tempfile.TemporaryDirectory = lambda **kwargs: nullcontext(str(root / "repeated"))
baseline.subprocess.run = lambda *args, **kwargs: None
baseline.pd.read_csv = lambda path: pd.DataFrame({"actual" if "repeated" in str(path) else "expected": [1]})
rejected(baseline.main)
regularization.load_data = lambda *args: (pd.DataFrame({"hackathon": ["outer"]}), None)
regularization.split_event = lambda data, event: (data, data)
rejected(lambda: regularization.run_study(root / "regularization"))
print("Пять проверок работают при -O")
"""
    env = {
        **os.environ,
        "PYTHONDONTWRITEBYTECODE": "1",
        "PYTHONUTF8": "1",
        "PYTHONPATH": os.pathsep.join(str(ROOT / p) for p in ("src", "scripts", "experiments")),
    }
    completed = subprocess.run(
        [sys.executable, "-B", "-O", "-c", code, str(tmp_path)],
        capture_output=True,
        text=True,
        encoding="utf-8",
        env=env,
        timeout=120,
    )
    assert completed.returncode == 0, completed.stdout + completed.stderr
