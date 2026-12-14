"""Сравнение табличных и графовых моделей на трёх хакатонах (Exploratory D)."""

from __future__ import annotations

import argparse
import platform
from copy import copy
from importlib.metadata import version
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd
import torch
from graph_exploratory_inputs import feature_blocks, load_inputs
from graph_exploratory_results import write_results
from sklearn.dummy import DummyClassifier
from sklearn.linear_model import LogisticRegression
from threadpoolctl import threadpool_limits
from torch_geometric.loader import DataLoader

from hackathon_ml.artifacts import digest, read_json
from hackathon_ml.artifacts import write_new_json as write_json
from hackathon_ml.gnn import build_graph_model as build_model
from hackathon_ml.gnn import fit_graph_model
from hackathon_ml.gnn import predict_graph_probabilities as predict
from hackathon_ml.graph_data import Inputs, graph_sets
from hackathon_ml.recipes import build_recipe, validate_recipe

LR = {"C": 1.0, "solver": "lbfgs", "max_iter": 1000, "tol": 1e-8}
CLASSICAL = ("dummy", "lr_original", "lr_graph_aggregates", "lr_metadata", "lr_code_profile")
NEURAL = ("pooling", "gin", "gin_tabular", "gin_calls")
ABLATION = "gin_test_no_edges"
THRESHOLD = 0.5


def make_plan(inputs: Inputs, protocol: dict, *, historical: bool = False) -> dict:
    plan = {
        "schema": 1,
        **inputs.fingerprint,
        "models": [*CLASSICAL, *NEURAL],
        "diagnostics": [ABLATION],
        "lr": LR,
        "threshold": THRESHOLD,
        "training": protocol["graph_training"],
        "device": "cpu",
        "threads": 1,
        "nn_score": "mean_of_three_probabilities_before_ap",
        "primary_gate": "FAIL",
    }
    if not historical:
        plan["computational_recipe"] = build_recipe("D")
    return plan


def view_edges(graphs, edges):
    views = []
    for graph, edge_index in zip(graphs, edges, strict=True):
        view = copy(graph)
        view.edge_index = edge_index
        views.append(view)
    return views


def run_fold(inputs: Inputs, fold: dict, config: dict, predictions: list, fits: list, losses: list) -> None:
    event = fold["heldout_event"]
    train, test = (inputs.frame.loc[fold[k]] for k in ("train_ids", "test_ids"))
    blocks = feature_blocks(inputs, train, test)
    train_graphs, test_graphs = graph_sets(inputs, train, test, blocks)
    train_calls = view_edges(train_graphs, (inputs.calls[pid] for pid in train.index))
    test_calls = view_edges(test_graphs, (inputs.calls[pid] for pid in test.index))
    empty_test = view_edges(test_graphs, (g.edge_index[:, :0] for g in test_graphs))
    y_train = train.is_winner.to_numpy()

    def record(method, seed, split, scores):
        frame = train if split == "train" else test
        if len(scores) != len(frame) or not np.isfinite(scores).all() or ((scores < 0) | (scores > 1)).any():
            raise FloatingPointError(
                f"Некорректные вероятности метода {method}, событие {event}, часть {split}"
            )
        predictions.extend(
            (method, event, seed, split, pid, int(label), float(score))
            for pid, label, score in zip(frame.index, frame.is_winner, scores, strict=True)
        )

    for method in CLASSICAL:
        if method == "dummy":
            model = DummyClassifier(strategy="prior")
            x_train, x_test = np.zeros((len(train), 1)), np.zeros((len(test), 1))
        else:
            model = LogisticRegression(**LR)
            x_train, x_test = blocks[method]
        start = perf_counter()
        model.fit(x_train, y_train)
        duration = perf_counter() - start
        params = 1 if method == "dummy" else model.coef_.size + model.intercept_.size
        iterations = None if method == "dummy" else int(model.n_iter_[0])
        if iterations is not None and iterations >= LR["max_iter"]:
            raise RuntimeError(f"Метод {method} достиг лимита итераций LR на событии {event}")
        fits.append((method, event, "fixed", params, duration, iterations))
        record(method, "fixed", "train", model.predict_proba(x_train)[:, 1])
        record(method, "fixed", "test", model.predict_proba(x_test)[:, 1])

    for seed in config["seeds"]:
        for method in NEURAL:
            fit_graphs, eval_graphs = (
                (train_calls, test_calls) if method == "gin_calls" else (train_graphs, test_graphs)
            )
            model = build_model(
                method, seed, train_graphs[0].num_node_features, blocks["lr_original"][0].shape[1]
            )
            loader = DataLoader(
                fit_graphs,
                batch_size=config["batch_size"],
                shuffle=True,
                generator=torch.Generator().manual_seed(seed),
            )
            start = perf_counter()
            loss = fit_graph_model(model, loader, epochs=config["epochs"], lr=config["lr"], device="cpu")
            duration = perf_counter() - start
            tag = str(seed)
            fits.append(
                (
                    method,
                    event,
                    tag,
                    sum(p.numel() for p in model.parameters() if p.requires_grad),
                    duration,
                    None,
                )
            )
            losses.extend((method, event, tag, ep, value) for ep, value in enumerate(loss, 1))
            record(method, tag, "train", predict(model, fit_graphs, config["batch_size"]))
            record(method, tag, "test", predict(model, eval_graphs, config["batch_size"]))
            if method == "gin":
                record(ABLATION, tag, "test", predict(model, empty_test, config["batch_size"]))
    print(f"{event}: обучение завершено, {len(train)} проектов в обучении, {len(test)} в тесте", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("protocol", "a1", "source", "analytical", "cache", "plan"):
        parser.add_argument(f"--{key}", type=Path, required=True)
    action = parser.add_mutually_exclusive_group(required=True)
    action.add_argument(
        "--freeze", action="store_true", help="сохранить хеши входов и настройки без обучения"
    )
    action.add_argument("--out", type=Path, help="новый каталог для результатов обучения")
    parser.add_argument(
        "--historical-recipe", action="store_true", help="проверить прежний формат без нового SHA-рецепта"
    )
    args = parser.parse_args()
    if args.freeze and args.historical_recipe:
        parser.error("Нельзя фиксировать новый запуск в историческом формате")
    local_data = Path(__file__).resolve().parents[1] / "data"
    if any(
        not path.resolve().is_relative_to(local_data) for path in (args.plan, args.out) if path is not None
    ):
        parser.error("Для плана и построчных прогнозов укажите путь внутри игнорируемого data/")
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    with threadpool_limits(limits=1):
        inputs = load_inputs(args.protocol, args.a1, args.source, args.analytical, args.cache)
        plan = make_plan(inputs, read_json(args.protocol), historical=args.historical_recipe)
        if args.freeze:
            args.plan.parent.mkdir(parents=True, exist_ok=True)
            write_json(args.plan, plan)
            print(
                f"Зафиксировано {len(inputs.frame)} проектов, SHA-256 плана {digest(args.plan)}", flush=True
            )
            return
        saved = read_json(args.plan)
        validate_recipe(saved, "D", historical=args.historical_recipe)
        if saved != plan:
            raise ValueError("Входы или настройки обучения расходятся с зафиксированным планом")
        args.out.mkdir(parents=True)
        predictions, fits, losses = [], [], []
        for fold in inputs.folds:
            run_fold(inputs, fold, plan["training"], predictions, fits, losses)
        expected_runs = {method: ("fixed",) for method in CLASSICAL}
        expected_runs.update(
            {method: tuple(map(str, plan["training"]["seeds"])) for method in (*NEURAL, ABLATION)}
        )
        write_results(
            args.out,
            pd.DataFrame(
                predictions, columns=["model", "event", "seed", "split", "project_id", "label", "score"]
            ),
            pd.DataFrame(
                fits, columns=["model", "event", "seed", "parameters", "fit_seconds", "lr_iterations"]
            ),
            pd.DataFrame(losses, columns=["model", "event", "seed", "epoch", "train_bce"]),
            THRESHOLD,
            folds=inputs.folds,
            labels=inputs.frame.is_winner,
            expected_runs=expected_runs,
            test_only=(ABLATION,),
        )
        write_json(
            args.out / "run.json",
            {
                "plan_sha256": digest(args.plan),
                "input_sha256": plan["input_sha256"],
                "recipe_format": "historical-v1-unverified" if args.historical_recipe else "computational-v2",
                **(
                    {"computational_recipe": plan["computational_recipe"]}
                    if not args.historical_recipe
                    else {}
                ),
                "cohort_sha256": plan["cohort_sha256"],
                "folds": plan["folds"],
                "primary_gate": plan["primary_gate"],
                "training": plan["training"],
                "lr": LR,
                "threshold": THRESHOLD,
                "device": "cpu",
                "threads": 1,
                "python": platform.python_version(),
                "platform": platform.platform(),
                "versions": {
                    k: version(k)
                    for k in (
                        "numpy",
                        "pandas",
                        "scikit-learn",
                        "torch",
                        "torch-geometric",
                        "matplotlib",
                        "threadpoolctl",
                    )
                },
            },
        )


if __name__ == "__main__":
    main()
