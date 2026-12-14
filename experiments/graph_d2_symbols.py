"""Сравнение двухслойной GIN и контроля без рёбер на символьных графах."""

from collections import Counter
from copy import copy
from time import perf_counter

import numpy as np
import torch
from torch_geometric.loader import DataLoader

from hackathon_ml.artifacts import digest, read_json, tensor_digest
from hackathon_ml.gnn import build_graph_model as build_model
from hackathon_ml.gnn import fit_graph_model
from hackathon_ml.gnn import predict_graph_probabilities as predict
from hackathon_ml.graph_data import symbol_graph

MODELS = ("dummy", "pooling", "gin")
PROJECTION = "local-ast-symbols-v1:type+language; reciprocal ownership; directed extracted imports/calls"


def load_symbols(inputs, protocol, cache):
    manifest_path = protocol.parent / "manifest.json"
    manifest = read_json(manifest_path)
    if digest(manifest_path) != inputs.fingerprint["input_sha256"]["manifest"]:
        raise ValueError("Манифест изменился до построения символьной проекции")
    graphs, audit, signatures = {}, Counter(), {}
    max_nodes = max_edges = 0
    for row in manifest["rows"]:
        pid = row["project_id"]
        if pid not in inputs.graphs:
            continue
        path = cache / "objects" / row["recipe"] / row["object"] / "graph.json"
        if digest(path) != row["graph_sha256"]:
            raise ValueError("Хеш символьного графа не совпадает с контрольной суммой A2")
        files = inputs.graphs[pid]
        graph, counts = symbol_graph(read_json(path), inputs.file_paths[pid], files)
        graph.validate(raise_on_error=True)
        audit.update(counts)
        audit.update(
            projects=1,
            projects_with_symbol_calls=bool(counts["calls"]),
            projects_with_internal_file_calls=bool(counts["within_file_calls"]),
            projects_with_cross_file_symbol_calls=bool(counts["between_file_calls"]),
            file_import_edges=files.num_edges,
            file_import_calls_edges=inputs.calls[pid].shape[1],
            symbol_edges=graph.num_edges,
        )
        max_nodes, max_edges = max(max_nodes, graph.num_nodes), max(max_edges, graph.num_edges)
        graphs[pid] = graph
        signatures[pid] = {"x": tensor_digest(graph.x), "edges": tensor_digest(graph.edge_index)}
    if set(graphs) != set(inputs.graphs):
        raise ValueError("Символьная проекция изменила состав когорты")
    return graphs, {**audit, "max_nodes": max_nodes, "max_edges": max_edges}, signatures


def run_symbol_fold(graphs, frame, fold, config, predictions, fits, losses):
    event = fold["heldout_event"]
    ordered = {split: frame.loc[fold[f"{split}_ids"], "is_winner"] for split in ("train", "test")}

    def samples(labels):
        result = []
        for pid, y in labels.items():
            g = copy(graphs[pid])
            g.y = torch.tensor([y], dtype=torch.float32)
            result.append(g)
        return result

    def record(method, seed, split, scores):
        labels = ordered[split]
        if not np.isfinite(scores).all():
            raise FloatingPointError(f"Неконечная оценка для метода {method}, событие {event}")
        predictions.extend(
            (method, event, seed, split, pid, int(y), float(p))
            for (pid, y), p in zip(labels.items(), scores, strict=True)
        )

    train, test = map(samples, ordered.values())
    start = perf_counter()
    prior = float(ordered["train"].mean())
    fits.append(("dummy", event, "fixed", 1, perf_counter() - start, None))
    for split, labels in ordered.items():
        record("dummy", "fixed", split, np.full(len(labels), prior))
    for seed in config["seeds"]:
        for method in MODELS[1:]:
            model = build_model(method, seed, train[0].num_node_features, 0)
            loader = DataLoader(
                train,
                batch_size=config["batch_size"],
                shuffle=True,
                generator=torch.Generator().manual_seed(seed),
            )
            start = perf_counter()
            loss = fit_graph_model(model, loader, epochs=config["epochs"], lr=config["lr"], device="cpu")
            seconds = perf_counter() - start
            tag = str(seed)
            fits.append(
                (
                    method,
                    event,
                    tag,
                    sum(p.numel() for p in model.parameters() if p.requires_grad),
                    seconds,
                    None,
                )
            )
            losses.extend((method, event, tag, ep, value) for ep, value in enumerate(loss, 1))
            record(method, tag, "train", predict(model, train, config["batch_size"]))
            record(method, tag, "test", predict(model, test, config["batch_size"]))
    print(f"Символьные графы, {event}: {len(train)} проектов в обучении, {len(test)} в тесте", flush=True)
