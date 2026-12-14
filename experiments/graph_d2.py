"""Абляция групп признаков, символьная проекция и анализ чувствительности D2."""

from __future__ import annotations

import argparse
import platform
from importlib.metadata import version
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from graph_d2_symbols import MODELS, PROJECTION, load_symbols, run_symbol_fold
from graph_exploratory import ABLATION, CLASSICAL, LR, NEURAL, THRESHOLD, make_plan, run_fold
from graph_exploratory_inputs import (
    EXPECTED_COUNTS,
    ROOT,
    load_inputs,
)
from graph_exploratory_results import write_results
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

from hackathon_ml.artifacts import digest, read_json
from hackathon_ml.artifacts import write_new_json as write_json
from hackathon_ml.evaluation.audit import ranking_ap as ranking_ap
from hackathon_ml.evaluation.graph import KEY, SPLIT_KEY, fold_metrics, validate_predictions
from hackathon_ml.features.metadata import METADATA_FEATURES, encode_metadata_fold
from hackathon_ml.graph_data import LANGUAGES, code_profile
from hackathon_ml.recipes import build_recipe, validate_recipe

SEVEN = {
    **EXPECTED_COUNTS,
    "madhacks": (8, 1),
    "madhacks-fall-2025": (20, 4),
    "pennapps-xxv": (11, 3),
    "treehacks-2024": (15, 1),
}
SIZE = ("source_files", "source_bytes", "source_lines")
SYMBOLS = ("functions", "classes")
LANG = tuple(f"language_{k}" for k in LANGUAGES)
PROFILE = SIZE + SYMBOLS + LANG
META = (
    "description_words",
    "tagline_words",
    "unique_github_repositories",
    "readme_content_present",
    "video_link_present",
)
LINKS = ("imports_per_file", "calls_per_function", "largest_import_component_share")
ABLATIONS = {
    "size": SIZE,
    "languages": LANG,
    "symbols": SYMBOLS,
    "profile": PROFILE,
    "metadata_profile": META + PROFILE,
    "metadata_profile_links": META + PROFILE + LINKS,
}
SCORES = ["model", "event", "seed", "split", "project_id", "label", "score"]


def ablation_blocks(inputs, train, test):
    n = len(train)
    code = np.stack([code_profile(inputs.graphs[pid]) for pid in (*train.index, *test.index)])
    numeric = StandardScaler().fit(code[:n, :5]).transform(code[:, :5])
    meta_train, meta_test, _ = encode_metadata_fold(train, test)
    meta = np.concatenate((meta_train, meta_test))[:, [METADATA_FEATURES.index(k) for k in META]]
    links = np.log1p(pd.concat((train, test)).loc[:, list(LINKS)].to_numpy())
    links = StandardScaler().fit(links[:n]).transform(links)
    combined = pd.DataFrame(
        np.column_stack((meta, numeric, code[:, 5:], links)), columns=META + PROFILE + LINKS
    )
    return {
        key: (
            combined.iloc[:n].loc[:, list(cols)].to_numpy(),
            combined.iloc[n:].loc[:, list(cols)].to_numpy(),
        )
        for key, cols in ABLATIONS.items()
    }


def run_ablation(inputs, out):
    predictions, iterations = [], []
    for fold in inputs.folds:
        train, test = (inputs.frame.loc[fold[k]] for k in ("train_ids", "test_ids"))
        for name, (x_train, x_test) in ablation_blocks(inputs, train, test).items():
            model = LogisticRegression(**LR).fit(x_train, train.is_winner)
            if model.n_iter_[0] >= LR["max_iter"]:
                raise RuntimeError(f"Логистическая регрессия не сошлась: {name}, {fold['heldout_event']}")
            iterations.append((name, fold["heldout_event"], int(model.n_iter_[0]), x_train.shape[1]))
            for split, frame, x in (("train", train, x_train), ("test", test, x_test)):
                scores = model.predict_proba(x)[:, 1]
                predictions.extend(
                    (name, fold["heldout_event"], "fixed", split, pid, int(y), float(p))
                    for pid, y, p in zip(frame.index, frame.is_winner, scores, strict=True)
                )
    raw = pd.DataFrame(predictions, columns=SCORES)
    validate_predictions(raw, inputs.folds, inputs.frame.is_winner, {name: ("fixed",) for name in ABLATIONS})
    folds = fold_metrics(raw, SPLIT_KEY, THRESHOLD)
    summary = (
        folds.pivot(index=["model", "event"], columns="split", values="average_precision")
        .groupby(level="model")
        .mean()
    )
    save(folds, out / "fold_metrics.csv")
    save(
        summary.rename(columns={"train": "macro_train_ap", "test": "macro_test_ap"}).reset_index(),
        out / "summary.csv",
    )
    save(pd.DataFrame(iterations, columns=["model", "event", "lr_iterations", "features"]), out / "fits.csv")
    save(raw, out / "scores.csv")
    return raw


def run_neural_series(inputs, config, out, symbols):
    predictions, fits, losses = [], [], []
    for fold in inputs.folds:
        if symbols is None:
            run_fold(inputs, fold, config, predictions, fits, losses)
        else:
            run_symbol_fold(symbols, inputs.frame, fold, config, predictions, fits, losses)
    raw = pd.DataFrame(predictions, columns=SCORES)
    expected_runs = {method: ("fixed",) for method in (CLASSICAL if symbols is None else ("dummy",))}
    expected_runs.update(
        {
            method: tuple(map(str, config["seeds"]))
            for method in ((*NEURAL, ABLATION) if symbols is None else ("pooling", "gin"))
        }
    )
    write_results(
        out,
        raw,
        pd.DataFrame(fits, columns=["model", "event", "seed", "parameters", "fit_seconds", "lr_iterations"]),
        pd.DataFrame(losses, columns=["model", "event", "seed", "epoch", "train_bce"]),
        THRESHOLD,
        folds=inputs.folds,
        labels=inputs.frame.is_winner,
        expected_runs=expected_runs,
        test_only=(ABLATION,) if symbols is None else (),
    )
    return raw


def save(frame, path):
    frame.to_csv(path, index=False, lineterminator="\n", float_format="%.17g")


def verify(inputs, raw, out, *, ablation):
    # Каждую пару «модель, seed» сверяем с манифестом, затем пересчитываем AP в обеих частях.
    if ablation and set(raw.model) != set(ABLATIONS):
        raise ValueError("Отсутствует результат одного из вариантов абляции")
    if raw.duplicated(["model", "event", "seed", "split", "project_id"]).any():
        raise ValueError("Обнаружен повторный прогноз для проекта")
    scores = raw.groupby(KEY, as_index=False).score.mean()
    folds = {f["heldout_event"]: f for f in inputs.folds}
    for (model, seed, event, split), rows in raw.groupby(["model", "seed", "event", "split"]):
        ordered = rows.sort_values("project_id")
        ids = folds[event][f"{split}_ids"]
        if list(ordered.project_id) != ids or not np.array_equal(
            ordered.label, inputs.frame.loc[ids, "is_winner"]
        ):
            raise ValueError(f"Состав проектов расходится с протоколом: {model}/{seed}/{event}/{split}")
    table = pd.read_csv(out / "fold_metrics.csv").set_index(SPLIT_KEY)
    errors = []
    calculated = {}
    for (model, event, split), rows in scores.groupby(SPLIT_KEY):
        ap = ranking_ap(rows.label.to_numpy(), rows.score.to_numpy())
        calculated.setdefault((model, split), []).append(ap)
        errors.append(abs(ap - table.at[(model, event, split), "average_precision"]))
    summary = pd.read_csv(out / "summary.csv").set_index("model")
    for (model, split), values in calculated.items():
        if len(values) != len(folds):
            raise ValueError(f"Нет метрики одного из событий: {model}/{split}")
        errors.append(abs(np.mean(values) - summary.at[model, f"macro_{split}_ap"]))
    if max(errors) > 1e-14:
        raise ValueError(f"Расхождение при независимом пересчёте AP: {max(errors)}")
    result = {
        "fold_and_macro_ap_values": len(errors),
        "max_abs_ap_delta": max(errors),
        "score_rows": len(raw),
    }
    if ablation:
        frozen_d = pd.read_csv(ROOT / "results/graph_exploratory/fold_metrics.csv")
        original = (
            frozen_d[frozen_d.model == "lr_code_profile"].set_index(["event", "split"]).average_precision
        )
        delta = (table.loc["profile"].average_precision - original).abs().max()
        if delta > 1e-14:
            raise ValueError(
                "Полный профиль кода должен воспроизвести результат того же варианта Exploratory D"
            )
        result["max_abs_full_profile_delta_vs_d"] = float(delta)
    write_json(out / "verification.json", result)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("series", choices=("ablation", "sensitivity", "symbols"))
    for key in ("protocol", "a1", "source", "analytical", "cache", "plan"):
        parser.add_argument(f"--{key}", type=Path, required=True)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--freeze", action="store_true")
    mode.add_argument("--out", type=Path)
    parser.add_argument("--historical-recipe", action="store_true")
    args = parser.parse_args()
    if args.freeze and args.historical_recipe:
        parser.error("Нельзя фиксировать новый запуск в историческом формате")
    if any(not p.resolve().is_relative_to(ROOT / "data") for p in (args.plan, args.out) if p is not None):
        parser.error("План и построчные прогнозы должны оставаться внутри игнорируемого data/")
    ablation = args.series == "ablation"
    config = read_json(args.protocol)["graph_training"]
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    with threadpool_limits(limits=1):
        inputs = load_inputs(
            args.protocol,
            args.a1,
            args.source,
            args.analytical,
            args.cache,
            sensitivity_counts=SEVEN if args.series == "sensitivity" else None,
        )
        plan = {**make_plan(inputs, read_json(args.protocol), historical=True), "series": args.series}
        if not args.historical_recipe:
            plan["computational_recipe"] = build_recipe("D2")
        symbols = None
        if args.series == "symbols":
            symbols, audit, signatures = load_symbols(inputs, args.protocol, args.cache)
            plan.update(
                models=list(MODELS),
                diagnostics=[],
                projection=PROJECTION,
                projection_audit=audit,
                projection_sha256=signatures,
                training={k: v for k, v in config.items() if not k.endswith("projection")},
            )
        if ablation:
            plan.update(
                models=list(ABLATIONS),
                diagnostics=[],
                feature_columns={k: list(v) for k, v in ABLATIONS.items()},
            )
            del plan["training"], plan["nn_score"]
        if args.freeze:
            args.plan.parent.mkdir(parents=True, exist_ok=True)
            write_json(args.plan, plan)
            print(
                f"Серия {args.series} зафиксирована: {len(inputs.frame)} проектов, {len(inputs.folds)} событий. SHA-256: {digest(args.plan)}",
                flush=True,
            )
            return
        saved = read_json(args.plan)
        validate_recipe(saved, "D2", historical=args.historical_recipe)
        if saved != plan:
            raise ValueError("Входы или настройки D2 изменились после фиксации плана")
        args.out.mkdir(parents=True)
        raw = (
            run_ablation(inputs, args.out)
            if ablation
            else run_neural_series(inputs, config, args.out, symbols)
        )
        print(verify(inputs, raw, args.out, ablation=ablation), flush=True)
        public = {k: v for k, v in plan.items() if k != "projection_sha256"}
        public["recipe_format"] = "historical-v1-unverified" if args.historical_recipe else "computational-v2"
        public.update(
            plan_sha256=digest(args.plan),
            python=platform.python_version(),
            versions={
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
        )
        write_json(args.out / "run.json", public)


if __name__ == "__main__":
    main()
