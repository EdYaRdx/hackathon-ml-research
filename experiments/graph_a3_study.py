"""Парные LOHO-сравнения A3. Состав и параметры фиксируются до обучения."""

from __future__ import annotations

import argparse
from collections import Counter
import json
from pathlib import Path
import platform
from time import perf_counter

import numpy as np
import pandas as pd
from sklearn.dummy import DummyClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits
import torch
from torch_geometric.data import Data
from torch_geometric.loader import DataLoader

from graph_d2 import ranking_ap
from graph_exploratory import LR, THRESHOLD, build_model, predict, write_json
from graph_exploratory_inputs import Inputs, digest, graph_sets, read_json
from graph_exploratory_results import fold_metrics
from graph_loho_protocol import digest_ids
from graphify_to_pyg import LANGUAGE, LANGUAGES
from hackathon_ml.data.baseline import load_data
from hackathon_ml.features.metadata import encode_metadata_fold
from hackathon_ml.features.technology import encode_technology_fold
from hackathon_ml.gnn import fit_graph_model
from experiment_recipe import build_recipe, validate_recipe

ROOT = Path(__file__).resolve().parents[1]
LOCAL = ROOT / "data" / "graph_a3"
A2_SHA = "0f6f3c600924b4dd98e5a342b3b74ba5c33184cf98e3a3e97826693a52aff8d2"
LOHO_SHA = "ce209bd06b2172aaa9f3e11052359665b13a4670a1d83d05dbe5961c5a537067"
SEEDS = (7, 17, 29)
EPOCHS, BATCH, STEP = 30, 16, 0.001
BASE = ("dummy", "lr_original", "lr_files", "lr_syntax", "lr_graph")
NEURAL = ("pooling", "gin", "gin_tabular")
SYNTAX = ("syntax_functions_per_file", "syntax_classes_per_file", "syntax_imports_per_file",
          "syntax_local_imports_per_file", "syntax_calls_per_file")
AGGREGATES = ("graph_functions_per_file", "graph_classes_per_file", "graph_imports_per_file",
              "graph_calls_per_function", "graph_component_share")
ARMS = {
    "lr_original": (),
    "lr_files": ("files",),
    "lr_syntax": ("files", "ast"),
    "lr_graph": ("files", "ast", "graph"),
}
CONTRASTS = (
    ("lr_files", "lr_original"),
    ("lr_syntax", "lr_files"),
    ("lr_graph", "lr_syntax"),
    ("gin", "pooling"),
    ("gin_tabular", "gin"),
)


def fold(event, train, test):
    left, right = sorted(train), sorted(test)
    if not left or not right or set(left) & set(right):
        raise ValueError("Разбиение должно иметь непустые непересекающиеся части")
    return {"event": event, "train_ids": left, "test_ids": right,
            "train_sha256": digest_ids(left), "test_sha256": digest_ids(right)}


def prepare(args):
    manifest = read_json(args.manifest)
    frozen = read_json(args.previous)
    fingerprints = {key: digest(getattr(args, key)) for key in ("manifest", "previous", "source", "analytical")}
    if (fingerprints["previous"] != LOHO_SHA or frozen["manifest_sha256"] != A2_SHA
            or manifest["a2_sha256"] != A2_SHA or manifest["threshold"] != 90
            or manifest["protocol"] != "a3-independent-named-syntax-v1"
            or any(fingerprints[key] != frozen[f"{key}_sha256"] for key in ("source", "analytical"))):
        raise ValueError("Наборы данных должны совпадать с зафиксированной версией протокола")
    frame, _ = load_data(args.source, args.analytical)
    frame = frame.set_index("project_id")
    rows = {r["project_id"]: r for r in manifest["rows"]}
    if len(rows) != len(manifest["rows"]) or any((r["event"], r["outcome"]) !=
                                                (frame.at[pid, "hackathon"], frame.at[pid, "outcome"])
                                                for pid, r in rows.items()):
        raise ValueError("Идентичность, события или метки A3 не совпадают с аналитической выборкой")
    candidates = frame.loc[sorted(pid for pid, r in rows.items() if r["admit"]["90"])]
    if not len(candidates):
        raise ValueError("Нет графов после применения основного протокола")
    events = [event for event, group in candidates.groupby("hackathon") if group.is_winner.nunique() == 2]
    frame = candidates.loc[candidates.hackathon.isin(events)]
    full = [fold(event, frame.index[frame.hackathon != event], frame.index[frame.hackathon == event]) for event in events]
    old = [fold(f["heldout_event"], f["train_ids"], f["test_ids"]) for f in frozen["folds"]]
    if not set(pid for f in old for pid in f["test_ids"]) <= set(frame.index):
        raise ValueError("Исторический тест D не полностью доступен для строгого парного сравнения")
    expanded = [fold(f["event"], frame.index[frame.hackathon != f["event"]], f["test_ids"]) for f in old]
    for f in full + old + expanded:
        for key in ("train_ids", "test_ids"):
            if frame.loc[f[key], "is_winner"].nunique() != 2:
                raise ValueError("В train и test нужны оба класса")
        if (frame.loc[f["train_ids"], "hackathon"] == f["event"]).any() or not (
                frame.loc[f["test_ids"], "hackathon"] == f["event"]).all():
            raise ValueError("В обучение попало удержанное событие")
    if len(full) < 2:
        raise ValueError("Недостаточно событий для LOHO")
    plan = {"inputs_sha256": fingerprints, "coverage_threshold": 90, "lr": LR, "threshold": THRESHOLD,
            "neural": {"device": "cpu", "threads": 1, "seeds": SEEDS, "epochs": EPOCHS,
                       "batch_size": BATCH, "lr": STEP, "hidden_size": 32, "layers": 2, "pool": "mean"},
            "arms": ARMS, "graph_features": AGGREGATES, "syntax_features": SYNTAX,
            "cohort_sha256": digest_ids(sorted(frame.index)),
            "folds": {"a3_loho": full, "fixed_d_reference": old, "fixed_d_expanded": expanded}}
    # JSON-представление плана используется и при записи, и при строгой сверке.
    return frame, rows, json.loads(json.dumps(plan))


def graph_inputs(frame, rows):
    graphs = {}
    for pid in frame.index:
        row = rows[pid]
        projected = row["projection"]
        nodes = projected["nodes"]
        if not nodes or any(len(pair) != 2 or not (0 <= pair[0] < len(nodes) and 0 <= pair[1] < len(nodes))
                            for pair in projected["edges"]):
            raise ValueError("Некорректная файловая проекция A3")
        x = torch.zeros((len(nodes), len(LANGUAGES) + 4), dtype=torch.float32)
        for i, (suffix, *numbers) in enumerate(nodes):
            x[i, LANGUAGES.index(LANGUAGE[suffix])] = 1
            x[i, -4:] = torch.tensor(numbers, dtype=torch.float32)
        edge_index = (torch.tensor(projected["edges"], dtype=torch.long).T.contiguous()
                      if projected["edges"] else torch.empty((2, 0), dtype=torch.long))
        graphs[pid] = Data(x=x, edge_index=edge_index, num_nodes=len(nodes))
    return Inputs([], frame, graphs, {}, {}, {})


def arrays(frame, rows):
    def files(r):
        langs = Counter()
        for suffix, n in r["languages"].items():
            langs[LANGUAGE[suffix]] += n
        return [r["source_files"], r["source_bytes"], r["source_lines"],
                *(langs[k] / r["source_files"] for k in LANGUAGES)]

    return {
        "files": pd.DataFrame([files(rows[pid]) for pid in frame.index], index=frame.index),
        "ast": pd.DataFrame([[rows[pid]["syntax_features"][k] for k in SYNTAX]
                             for pid in frame.index], index=frame.index, dtype=float),
        "graph": pd.DataFrame([[rows[pid]["projection"]["graph_features"][k] for k in AGGREGATES]
                               for pid in frame.index], index=frame.index, dtype=float),
    }


def train_transform(values, train, test):
    a, b = [np.log1p(values.loc[part.index].to_numpy(dtype=float)) for part in (train, test)]
    imputer = SimpleImputer(strategy="median", keep_empty_features=True).fit(a)
    scaler = StandardScaler().fit(imputer.transform(a))
    return tuple(np.column_stack((scaler.transform(imputer.transform(x)), np.isnan(x))) for x in (a, b))


def design(train, test, source_blocks):
    training, testing, _, _ = encode_technology_fold(train, test)
    train_meta, test_meta, _ = encode_metadata_fold(train, test)
    raw = (np.column_stack((training, train_meta)), np.column_stack((testing, test_meta)))
    transformed = {name: train_transform(values, train, test) for name, values in source_blocks.items()}
    blocks = {"dummy": (np.zeros((len(train), 1)), np.zeros((len(test), 1)))}
    for model, names in ARMS.items():
        blocks[model] = tuple(np.column_stack([raw[i], *(transformed[name][i] for name in names)]) for i in range(2))
    return blocks

def run_fold(inputs, source_blocks, spec, raw, fits):
    event = spec["event"]
    train, test = (inputs.frame.loc[spec[k]] for k in ("train_ids", "test_ids"))
    blocks = design(train, test, source_blocks)
    labels = train.is_winner.to_numpy()

    def record(method, seed, train_scores, test_scores):
        for split, frame, scores in (("train", train, train_scores), ("test", test, test_scores)):
            if (np.shape(scores) != (len(frame),) or not np.isfinite(scores).all()
                    or ((scores < 0) | (scores > 1)).any()):
                raise ValueError(f"Недопустимые оценки {method}/{event}/{split}")
            raw.extend((method, event, seed, split, pid, int(y), float(p))
                       for pid, y, p in zip(frame.index, frame.is_winner, scores, strict=True))

    for method in BASE:
        x, v = blocks[method]
        model = DummyClassifier(strategy="prior") if method == "dummy" else LogisticRegression(**LR)
        start = perf_counter()
        model.fit(x, labels)
        elapsed = perf_counter() - start
        params = 1 if method == "dummy" else model.coef_.size + model.intercept_.size
        n_iter = None if method == "dummy" else int(model.n_iter_[0])
        fits.append((method, event, "fixed", params, elapsed, n_iter, n_iter is None or n_iter < LR["max_iter"]))
        record(method, "fixed", model.predict_proba(x)[:, 1], model.predict_proba(v)[:, 1])

    fit_graphs, eval_graphs = graph_sets(inputs, train, test, blocks)
    for seed in SEEDS:
        for method in NEURAL:
            model = build_model(method, seed, fit_graphs[0].num_node_features, blocks["lr_original"][0].shape[1])
            batches = DataLoader(fit_graphs, batch_size=BATCH, shuffle=True,
                                 generator=torch.Generator().manual_seed(seed))
            start = perf_counter()
            fit_graph_model(model, batches, epochs=EPOCHS, lr=STEP, device="cpu")
            elapsed = perf_counter() - start
            fits.append((method, event, str(seed), sum(p.numel() for p in model.parameters()), elapsed, None, None))
            record(method, str(seed), predict(model, fit_graphs, BATCH), predict(model, eval_graphs, BATCH))
    print(f"{event}: {len(train)} train, {len(test)} test", flush=True)


def prediction_frame(rows):
    columns = ["model", "event", "seed", "split", "project_id", "label", "score"]
    return pd.DataFrame(rows, columns=columns)


def fit_frame(rows):
    columns = ["model", "event", "seed", "parameters", "fit_seconds", "lr_iterations", "lr_converged"]
    return pd.DataFrame(rows, columns=columns)


def subset_expanded(predictions, specs):
    pieces = []
    for spec in specs:
        group = predictions[predictions.event == spec["event"]]
        pieces.append(group[(group.split == "train") | group.project_id.isin(spec["test_ids"])])
    return pd.concat(pieces, ignore_index=True)


def assess(raw, series, specs):
    if raw.duplicated(["model", "event", "seed", "split", "project_id"]).any():
        raise ValueError("Повторная оценка проекта")
    by_event = {f["event"]: f for f in specs}
    for model in (*BASE, *NEURAL):
        part = raw[raw.model == model]
        expected = {(f["event"], split, str(seed)) for f in specs for split in ("train", "test")
                    for seed in (SEEDS if model in NEURAL else ("fixed",))}
        observed = set()
        for (event, split, seed), rows in part.groupby(["event", "split", "seed"]):
            observed.add((event, split, seed))
            if sorted(rows.project_id) != by_event[event][f"{split}_ids"]:
                raise ValueError("Модели оценивают разные проекты")
        if expected != observed:
            raise ValueError("Отсутствует результат модели, события или seed")

    aggregated = raw.groupby(["model", "event", "split", "project_id", "label"], as_index=False).score.mean()
    per_fold = fold_metrics(aggregated, ["model", "event", "split"], THRESHOLD)
    per_seed = fold_metrics(raw, ["model", "event", "split", "seed"], THRESHOLD)
    for key, group in aggregated.groupby(["model", "event", "split"]):
        expected_ap = per_fold.set_index(["model", "event", "split"]).at[key, "average_precision"]
        if abs(ranking_ap(group.label.to_numpy(), group.score.to_numpy()) - expected_ap) > 1e-14:
            raise ValueError("Расхождение независимого пересчёта AP")
    per_fold["winner_share"] = per_fold.winners / per_fold.n
    per_seed["winner_share"] = per_seed.winners / per_seed.n
    macro_seed = (per_seed[per_seed.split == "test"].groupby(["model", "seed"], as_index=False)
                  .average_precision.mean().rename(columns={"average_precision": "macro_test_ap"}))
    rows = []
    for model, group in per_fold.groupby("model"):
        train, test = (group[group.split == s] for s in ("train", "test"))
        tp, fp, fn = (int(test[k].sum()) for k in ("true_positive", "false_positive", "false_negative"))
        seeds = macro_seed[macro_seed.model == model].macro_test_ap
        rows.append({"model": model, "events": len(test), "test_projects": int(test.n.sum()),
                     "test_winners": int(test.winners.sum()), "macro_train_ap": train.average_precision.mean(),
                     "macro_test_ap": test.average_precision.mean(), "macro_precision": test.precision.mean(),
                     "macro_recall": test.recall.mean(), "macro_f1": test.f1.mean(),
                     "pooled_precision": tp / (tp + fp) if tp + fp else 0,
                     "pooled_recall": tp / (tp + fn), "pooled_f1": 2 * tp / (2 * tp + fp + fn),
                     "winner_true_positive": tp, "winner_false_positive": fp,
                     "seed_sd_macro_ap": seeds.std()})
    return [df.assign(series=series) for df in (pd.DataFrame(rows), per_fold, per_seed, macro_seed)]


def contrasts(folds):
    matrix = folds[folds.split == "test"].pivot(index=["series", "event"], columns="model", values="average_precision")
    records = []
    for (series, event), row in matrix.iterrows():
        for new, old in CONTRASTS:
            records.append((series, event, new, old, row[new] - row[old]))
    for event in matrix.loc["fixed_d_reference"].index:
        for model in (*BASE, *NEURAL):
            delta = matrix.at[("fixed_d_expanded", event), model] - matrix.at[("fixed_d_reference", event), model]
            records.append(("matched_train_expansion", event, model, model, delta))
    pairs = pd.DataFrame(records, columns=["series", "event", "model", "control", "delta_ap"])
    macro = (pairs.groupby(["series", "model", "control"], as_index=False)
             .agg(macro_delta_ap=("delta_ap", "mean"), positive_events=("delta_ap", lambda x: int((x > 0).sum()))))
    return pairs, macro


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("manifest", "previous", "source", "analytical", "plan"):
        parser.add_argument(f"--{key}", type=Path, required=True)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--freeze", action="store_true")
    mode.add_argument("--out", type=Path)
    parser.add_argument("--historical-recipe", action="store_true")
    args = parser.parse_args()
    if args.freeze and args.historical_recipe:
        parser.error("Нельзя фиксировать новый запуск в историческом формате")
    if any(not p.resolve().is_relative_to(LOCAL.resolve()) for p in (args.manifest, args.plan, args.out) if p is not None):
        parser.error("Локальная когорта и построчные результаты остаются в data/graph_a3/")
    frame, rows, locked = prepare(args)
    locked["implementation_sha256"] = digest(Path(__file__))
    if not args.historical_recipe:
        locked["computational_recipe"] = build_recipe("A3")
    if args.freeze:
        write_json(args.plan, locked)
        print(f"Зафиксировано {len(frame)} проектов из {frame.hackathon.nunique()} событий. SHA-256: {digest(args.plan)}")
        return
    saved = read_json(args.plan)
    validate_recipe(saved, "A3", historical=args.historical_recipe)
    if saved != locked:
        raise ValueError("Входы или протокол изменились после фиксации плана")
    args.out.mkdir(parents=True)
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    begin = perf_counter()
    inputs = graph_inputs(frame, rows)
    source_blocks = arrays(frame, rows)
    raw = {}
    saved_fits = []
    with threadpool_limits(limits=1):
        for series in ("a3_loho", "fixed_d_reference"):
            predictions, fits = [], []
            for spec in locked["folds"][series]:
                run_fold(inputs, source_blocks, spec, predictions, fits)
            raw[series] = prediction_frame(predictions)
            saved_fits.append(fit_frame(fits).assign(series=series))
    raw["fixed_d_expanded"] = subset_expanded(raw["a3_loho"], locked["folds"]["fixed_d_expanded"])
    tables = [assess(predictions, series, locked["folds"][series]) for series, predictions in raw.items()]
    summary, folds, seeds, seed_scores = (pd.concat(parts, ignore_index=True) for parts in zip(*tables, strict=True))
    pair, macro = contrasts(folds)
    for name, df in {"summary": summary, "fold_metrics": folds, "seed_fold_metrics": seeds, "seed_summary": seed_scores,
                     "contrasts": pair, "macro_contrasts": macro, "fits": pd.concat(saved_fits, ignore_index=True)}.items():
        df.to_csv(args.out / f"{name}.csv", index=False, lineterminator="\n")
    for series, predictions in raw.items():
        predictions.loc[predictions.split == "test"].to_csv(args.out / f"oof-{series}.csv", index=False)
    write_json(args.out / "run.json", {"plan_sha256": digest(args.plan), "wall_seconds": perf_counter() - begin,
                                     "recipe_format": "historical-v1-unverified" if args.historical_recipe else "computational-v2",
                                     "torch": torch.__version__, "python": platform.python_version(),
                                     "fits": sum(map(len, saved_fits)), "device": "cpu", "threads": 1})


if __name__ == "__main__":
    main()

