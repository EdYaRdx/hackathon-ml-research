"""Сверка графовых входов и подготовка признаков для отдельных разбиений."""
from __future__ import annotations

from dataclasses import dataclass
from hashlib import file_digest, sha256
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler
import torch
from torch_geometric.data import Data

from graph_loho_protocol import digest_ids
from hackathon_ml.data.baseline import load_data
from hackathon_ml.features.metadata import encode_metadata_fold
from hackathon_ml.features.technology import encode_technology_fold

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from graph_features import FEATURES
from graphify_to_pyg import FileFeatureScaler, LANGUAGES, build_file_graph, load_file_graph

A2_PROTOCOL_SHA = "ce209bd06b2172aaa9f3e11052359665b13a4670a1d83d05dbe5961c5a537067"
EXPECTED_COUNTS = {"cal-hacks-12-0": (78, 8), "treehacks-2025": (31, 10), "treehacks-2026": (46, 6)}


def digest(path: Path) -> str:
    with path.open("rb") as stream:
        return file_digest(stream, "sha256").hexdigest()


def read_json(path: Path):
    return json.loads(path.read_bytes())


def tensor_digest(tensor: torch.Tensor) -> str:
    cpu = tensor.contiguous().numpy()
    fingerprint = sha256(f"{cpu.dtype}:{cpu.shape}\n".encode())
    fingerprint.update(cpu.tobytes())
    return fingerprint.hexdigest()


@dataclass(frozen=True)
class Inputs:
    folds: list[dict]
    frame: pd.DataFrame
    graphs: dict[str, Data]
    calls: dict[str, torch.Tensor]
    fingerprint: dict
    file_paths: dict[str, tuple[str, ...]]


def load_inputs(protocol_path: Path, a1: Path, source: Path, analytical: Path, cache: Path, *,
                sensitivity_counts: dict[str, tuple[int, int]] | None = None) -> Inputs:
    manifest_path = protocol_path.parent / "manifest.json"
    frozen = read_json(protocol_path)
    manifest = read_json(manifest_path)
    hashes = {"protocol": digest(protocol_path), "manifest": digest(manifest_path), "a1": digest(a1),
              "source": digest(source), "analytical": digest(analytical)}
    if (hashes["protocol"] != A2_PROTOCOL_SHA or hashes["manifest"] != frozen["manifest_sha256"]
            or hashes["a1"] != manifest["summary"]["a2"]["base_manifest_sha256"]
            or hashes["source"] != frozen["source_sha256"] or hashes["analytical"] != frozen["analytical_sha256"]
            or frozen["mode"] != "exploratory_proposal_only" or frozen["strict_forecasting"] or frozen["model_fits_run"]):
        raise ValueError("Входы должны соответствовать протоколу A2, сохранённому до обучения")
    counts = EXPECTED_COUNTS if sensitivity_counts is None else sensitivity_counts
    folds = frozen["folds"]
    if sensitivity_counts is not None:
        eligible = {event: (sum(c.values()), c["winner"]) for event, c in frozen["coverage"].items() if min(c.values()) > 0}
        if counts != eligible:
            raise ValueError("Для анализа чувствительности нужны события A2 с обоими классами")
        by_event = {event: [] for event in counts}
        for row in manifest["rows"]:
            if row["retrospective_eligible"] and row["hackathon"] in by_event:
                by_event[row["hackathon"]].append(row["project_id"])
        folds = []
        for event in sorted(by_event):
            test = sorted(by_event[event])
            train = sorted(pid for other, ids in by_event.items() if other != event for pid in ids)
            folds.append({"heldout_event": event, "train_ids": train, "test_ids": test,
                          "train_sha256": digest_ids(train), "test_sha256": digest_ids(test)})
        for original in frozen["folds"]:
            if not any(f["heldout_event"] == original["heldout_event"] and f["test_ids"] == original["test_ids"] for f in folds):
                raise ValueError("Расширенные разбиения должны сохранить исходные удержанные события")
    test_ids = [pid for f in folds for pid in f["test_ids"]]
    cohort = set(test_ids)
    if (len(cohort) != sum(n for n, _ in counts.values()) or len(test_ids) != len(cohort)
            or [f["heldout_event"] for f in folds] != sorted(counts)):
        raise ValueError("Нужны зафиксированные удержанные события и ровно одно тестовое назначение на проект")
    rows = {r["project_id"]: r for r in manifest["rows"] if r["project_id"] in cohort}
    if (len(rows) != len(cohort) or any(r["status"] != "qualified" or not r["retrospective_eligible"]
                                       or r["strict_eligible"] for r in rows.values())):
        raise ValueError("Проект из зафиксированной когорты отсутствует или не прошёл ретроспективный отбор")
    for key in ("repo_id", "sha", "source_tree_sha256"):
        if len({r.get(key) for r in rows.values() if r.get(key)}) != len(cohort):
            raise ValueError(f"В зафиксированной когорте отсутствует или повторяется {key}")
    full, _ = load_data(source, analytical)
    ids = sorted(cohort)
    frame = full.set_index("project_id").loc[ids].copy()
    if any((frame.at[pid, "hackathon"], frame.at[pid, "outcome"]) != (r["hackathon"], r["outcome"])
           for pid, r in rows.items()):
        raise ValueError("Метка или мероприятие расходится с манифестом A2")
    for f in folds:
        event = f["heldout_event"]
        expected = sorted(frame.index[frame.hackathon == event])
        train = sorted(cohort - set(expected))
        if (f["test_ids"] != expected or f["train_ids"] != train or digest_ids(expected) != f["test_sha256"]
                or digest_ids(train) != f["train_sha256"] or (len(expected), int(frame.loc[expected, "is_winner"].sum())) != counts[event]):
            raise ValueError(f"Тестовое событие или состав обучающей части расходится с протоколом: {event}")
    aggregates = np.array([[rows[pid][key] for key in FEATURES] for pid in ids], dtype=np.float64)
    if not np.isfinite(aggregates).all() or (aggregates < 0).any():
        raise ValueError("Графовые агрегаты отсутствуют или содержат недопустимые значения")
    frame.loc[:, list(FEATURES)] = aggregates
    graphs, calls, projections, file_paths = {}, {}, {}, {}
    for pid in ids:
        row = rows[pid]
        object_dir = cache / "objects" / row["recipe"] / row["object"]
        certificate = protocol_path.parent / "reviews" / f"{row['rank']:05d}.json"
        review = (row, certificate) if row.get("a2_review_sha256") else None
        basic, paths = load_file_graph(object_dir, file_features=True, requalification=review)
        raw = (object_dir / "graph.json").read_bytes()
        if sha256(raw).hexdigest() != row["graph_sha256"]:
            raise ValueError("Граф изменился во время построения проекции")
        extra, extra_paths = build_file_graph(json.loads(raw), paths, include_calls=True)
        if paths != extra_paths or basic.num_nodes != extra.num_nodes:
            raise ValueError("Проекция изменила перечень узлов")
        graphs[pid], calls[pid], file_paths[pid] = basic, extra.edge_index, paths
        projections[pid] = {"node_features": tensor_digest(basic.x), "imports": tensor_digest(basic.edge_index),
                            "imports_calls": tensor_digest(extra.edge_index)}
    fingerprint = {"input_sha256": hashes, "cohort_sha256": digest_ids(ids),
                   "folds": [{k: f[k] for k in ("heldout_event", "train_sha256", "test_sha256")} for f in folds],
                   "projection_sha256": projections}
    return Inputs(folds, frame, graphs, calls, fingerprint, file_paths)


def code_profile(graph: Data) -> np.ndarray:
    """Возвращает суммы счётчиков и доли языков внутри одного проекта."""
    x = graph.x.numpy().astype(np.float64, copy=False)
    n = len(LANGUAGES)
    return np.r_[np.log1p(x.shape[0]), np.log1p(x[:, n:].sum(axis=0)), x[:, :n].mean(axis=0)]


def feature_blocks(inputs: Inputs, train: pd.DataFrame, test: pd.DataFrame) -> dict:
    train_m, test_m, _ = encode_metadata_fold(train, test)
    train_t, test_t, _, _ = encode_technology_fold(train, test)
    x_train = np.column_stack((train_t, train_m))
    x_test = np.column_stack((test_t, test_m))
    agg = StandardScaler().fit(np.log1p(train[list(FEATURES)].to_numpy()))
    profile_train = np.stack([code_profile(inputs.graphs[pid]) for pid in train.index])
    profile_test = np.stack([code_profile(inputs.graphs[pid]) for pid in test.index])
    profile = StandardScaler().fit(profile_train[:, :5])

    def with_profile(x):
        return np.column_stack((profile.transform(x[:, :5]), x[:, 5:]))

    return {"lr_original": (x_train, x_test), "lr_metadata": (train_m, test_m),
            "lr_graph_aggregates": (np.column_stack((x_train, agg.transform(np.log1p(train[list(FEATURES)].to_numpy())))),
                                    np.column_stack((x_test, agg.transform(np.log1p(test[list(FEATURES)].to_numpy()))))),
            "lr_code_profile": (with_profile(profile_train), with_profile(profile_test))}


def graph_sets(inputs: Inputs, train: pd.DataFrame, test: pd.DataFrame, blocks: dict) -> tuple[list[Data], list[Data]]:
    scaler = FileFeatureScaler.fit(inputs.graphs[pid] for pid in train.index)

    def samples(frame, tabular):
        graphs = []
        for pid, label, tab in zip(frame.index, frame.is_winner, tabular, strict=True):
            g = scaler.transform(inputs.graphs[pid])
            graphs.append(Data(x=g.x, edge_index=g.edge_index, num_nodes=g.num_nodes,
                               y=torch.tensor([label], dtype=torch.float32),
                               tabular=torch.tensor(tab[None, :], dtype=torch.float32)))
        return graphs

    return (samples(train, blocks["lr_original"][0]), samples(test, blocks["lr_original"][1]))
