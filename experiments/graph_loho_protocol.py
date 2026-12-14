"""Фиксация аналитической когорты A2 и общих LOHO-разбиений без обучения."""

from __future__ import annotations

import argparse
import json
from collections import Counter
from hashlib import sha256
from pathlib import Path
from tempfile import NamedTemporaryFile

from hackathon_ml.artifacts import digest_ids as digest_ids
from hackathon_ml.data.baseline import load_data
from hackathon_ml.evaluation.splits import split_event
from hackathon_ml.features.metadata import metadata_values

MIN_EVENTS, MIN_PROJECTS, MIN_PER_CLASS = 4, 20, 5
MODEL_SPECS = {
    "dummy_prior": {"strategy": "prior"},
    "lr_original": {"features": "technology + 9 metadata", "C": 1, "solver": "lbfgs", "max_iter": 1000},
    "lr_graph_aggregates": {
        "features": "same tabular + six graph aggregates",
        "C": 1,
        "solver": "lbfgs",
        "max_iter": 1000,
    },
    "gin": {"features": "file graph"},
    "gin_tabular": {"features": "file graph + same tabular"},
    "pooling_control": {"features": "same file features, no message passing"},
}
GRAPH_TRAINING = {
    "hidden": 32,
    "layers": 2,
    "pool": "mean",
    "loss": "BCEWithLogitsLoss",
    "optimizer": "Adam",
    "lr": 0.001,
    "epochs": 30,
    "batch_size": 16,
    "seeds": [7, 17, 29],
    "primary_projection": "imports",
    "sensitivity_projection": "imports + direct AST calls",
}
FEATURE_CONTRACT = {
    "tabular": {
        "technology": "encode_technology_fold",
        "metadata": "encode_metadata_fold",
        "fit": "outer_train_projects",
    },
    "graph_aggregates": {
        "count": 6,
        "transform": "log1p then population z-score over outer_train_projects",
        "call_policy": "historical all local AST calls; not matched to GIN edge information",
    },
    "file_graphs": {
        "file_features": True,
        "language": "fixed one-hot by suffix",
        "numeric_order": ["bytes", "lines", "functions", "classes"],
        "transform": "log1p then population z-score over outer_train_files",
        "zero_variance_scale": 1,
        "missing_source": "reject",
    },
    "topology_contrast": ["gin", "pooling_control"],
    "gin_tabular_attribution": "joint input comparison; no isolated effect of message passing with tabular inputs",
}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--manifest", type=Path, required=True)
    p.add_argument("--source", type=Path, required=True)
    p.add_argument("--analytical", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    args = p.parse_args()
    if args.output.exists():
        p.error("Укажите новый путь для файла протокола")
    if not args.output.resolve().is_relative_to(Path(__file__).resolve().parents[1] / "data"):
        p.error("Протокол с ID проектов должен сохраняться в игнорируемом data/")
    raw = args.manifest.read_bytes()
    manifest = json.loads(raw)
    if "a2" not in manifest["summary"]:
        p.error("Нужен манифест с версией проверки A2")
    rows = [r for r in manifest["rows"] if r["retrospective_eligible"]]
    for key in ("project_id", "repo_id", "sha", "source_tree_sha256"):
        keys = [r[key] for r in rows]
        if any(not key for key in keys) or len(set(keys)) != len(keys):
            raise ValueError(f"В ретроспективной когорте отсутствует или повторяется {key}")
    projects, _ = load_data(args.source, args.analytical)
    projects = projects.set_index("project_id", drop=False)
    identity = {r["project_id"]: r for r in rows}
    common = projects.loc[sorted(identity)].reset_index(drop=True)
    for row in common.itertuples(index=False):
        source = identity[row.project_id]
        if (
            row.hackathon != source["hackathon"]
            or row.outcome != source["outcome"]
            or source["strict_eligible"]
        ):
            raise ValueError("Событие, метка или сведения о доступности расходятся со строкой A2")
    metadata_values(common)  # Проверяет состав и значения метаданных без оценки параметров.
    counts = Counter((r["hackathon"], r["outcome"]) for r in rows)
    coverage = {
        e: {y: counts[e, y] for y in ("winner", "non_winner")} for e in sorted(common["hackathon"].unique())
    }
    events = [
        e for e, c in coverage.items() if sum(c.values()) >= MIN_PROJECTS and min(c.values()) >= MIN_PER_CLASS
    ]
    if events != manifest["summary"]["eligible_events"]:
        raise ValueError("Покрытие в манифесте не совпадает с пересчётом по присоединённым меткам")
    mode = "primary_ready" if len(events) >= MIN_EVENTS else "exploratory_proposal_only"
    folds = []
    candidate = common.loc[common["hackathon"].isin(events)]
    for event in events if len(events) >= 2 else ():
        train, test = split_event(candidate, event)
        train_ids = sorted(train["project_id"])
        test_ids = sorted(test["project_id"])
        folds.append(
            {
                "heldout_event": event,
                "train_ids": train_ids,
                "test_ids": test_ids,
                "train_sha256": digest_ids(train_ids),
                "test_sha256": digest_ids(test_ids),
            }
        )
    expected_ids = sorted(candidate["project_id"])
    if folds and sorted(pid for fold in folds for pid in fold["test_ids"]) != expected_ids:
        raise RuntimeError("Тестовые части LOHO должны покрывать каждого кандидата ровно один раз")
    result = {
        "scenario": "retrospective_association",
        "mode": mode,
        "strict_forecasting": False,
        "manifest_sha256": sha256(raw).hexdigest(),
        "coverage": coverage,
        "retrospective_projects": len(rows),
        "source_sha256": sha256(args.source.read_bytes()).hexdigest(),
        "analytical_sha256": sha256(args.analytical.read_bytes()).hexdigest(),
        "events": events,
        "comparison_projects": len(expected_ids),
        "folds": folds,
        "models": MODEL_SPECS,
        "feature_contract": FEATURE_CONTRACT,
        "graph_training": GRAPH_TRAINING,
        "model_fits_run": False,
    }
    args.output.parent.mkdir(exist_ok=True, parents=True)
    with NamedTemporaryFile(mode="w", encoding="utf-8", dir=args.output.parent, delete=False) as f:
        json.dump(result, f, ensure_ascii=False, indent=2)
    Path(f.name).replace(args.output)
    print(
        mode,
        "ретроспективных проектов:",
        len(rows),
        "в когорте сравнения:",
        len(expected_ids),
        "события:",
        events,
    )


if __name__ == "__main__":
    main()
