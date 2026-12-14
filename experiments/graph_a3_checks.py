"""Проверки ID, чувствительности к MadHacks и представления связей после A3."""

import argparse
import hashlib
import json
from collections import Counter
from pathlib import Path

import pandas as pd
from graph_a3_study import BASE, CONTRASTS, LOCAL, NEURAL, SEEDS
from graph_d2 import ranking_ap
from graph_exploratory_results import fold_metrics
from graph_loho_protocol import digest_ids


def check_predictions(directory, plan, historical, labels):
    """Сверяет фактические OOF по каждому методу и seed с закреплёнными ID."""
    audit = []
    historical = historical.assign(seed=historical.seed.astype(str))
    for series, specs in plan["folds"].items():
        raw = pd.read_csv(directory / f"oof-{series}.csv", dtype={"project_id": str, "seed": str})
        if raw.duplicated(["model", "event", "seed", "project_id"]).any():
            raise ValueError("Повторные OOF-оценки")
        for spec in specs:
            ids = spec["test_ids"]
            if digest_ids(ids) != spec["test_sha256"]:
                raise ValueError("Не совпадает хеш тестовых ID")
            for model in (*BASE, *NEURAL):
                seeds = SEEDS if model in NEURAL else ("fixed",)
                for seed in seeds:
                    group = raw[(raw.event == spec["event"]) & (raw.model == model) & (raw.seed == str(seed))]
                    if group.split.ne("test").any() or sorted(group.project_id) != ids:
                        raise ValueError("Фактические OOF расходятся с тестовыми ID")
                    if any(int(r.label) != labels[r.project_id] for r in group.itertuples()):
                        raise ValueError("Метка OOF расходится с манифестом A3")
                    reference = historical[
                        (historical.event == spec["event"]) & (historical.model == "dummy")
                    ].sort_values("project_id")
                    if series.startswith("fixed_d"):
                        actual = group.sort_values("project_id")
                        if list(reference.project_id) != ids or list(actual.label) != list(reference.label):
                            raise ValueError("Прежние тестовые проекты или метки изменились")
            audit.append(
                {
                    "series": series,
                    "event": spec["event"],
                    "test_projects": len(ids),
                    "test_ids_sha256": digest_ids(ids),
                    "train_projects": len(spec["train_ids"]),
                    "train_ids_sha256": digest_ids(spec["train_ids"]),
                    "historical_test_exact": series.startswith("fixed_d"),
                }
            )
        expected = sum(len(f["test_ids"]) for f in specs) * (len(BASE) + len(NEURAL) * len(SEEDS))
        if len(raw) != expected:
            raise ValueError("Лишние OOF-оценки")
        ensemble = raw.groupby(["model", "event", "project_id", "label"], as_index=False).score.mean()
        ensemble["split"] = "test"
        recomputed = fold_metrics(ensemble, ["model", "event", "split"], 0.5)
        saved = pd.read_csv(directory / "fold_metrics.csv")
        saved = saved[(saved.series == series) & (saved.split == "test")]
        index = ["model", "event", "split"]
        columns = list(recomputed.columns)
        pd.testing.assert_frame_equal(
            recomputed.set_index(index).sort_index(),
            saved[columns].set_index(index).sort_index(),
            check_exact=False,
            rtol=0,
            atol=1e-14,
        )
        for (model, event), group in ensemble.groupby(["model", "event"]):
            expected_ap = recomputed[
                (recomputed.model == model) & (recomputed.event == event)
            ].average_precision.item()
            if abs(ranking_ap(group.label.to_numpy(), group.score.to_numpy()) - expected_ap) > 1e-14:
                raise ValueError("Не совпал независимый пересчёт AP")
    return pd.DataFrame(audit)


def sensitivity(folds):
    """Исключает тестовую метрику MadHacks из среднего, сохраняя обученные модели."""
    test = folds[(folds.series == "a3_loho") & (folds.split == "test")]
    output = []
    for name, group in (("all_seven", test), ("without_madhacks", test[test.event != "madhacks"])):
        for model, events in group.groupby("model"):
            tp, fp, fn = (events[k].sum() for k in ("true_positive", "false_positive", "false_negative"))
            output.append(
                {
                    "diagnostic": name,
                    "model": model,
                    "events": len(events),
                    "test_projects": int(events.n.sum()),
                    "winners": int(events.winners.sum()),
                    "macro_test_ap": events.average_precision.mean(),
                    "macro_precision": events.precision.mean(),
                    "macro_recall": events.recall.mean(),
                    "macro_f1": events.f1.mean(),
                    "pooled_precision": tp / (tp + fp) if tp + fp else 0,
                    "pooled_recall": tp / (tp + fn),
                    "pooled_f1": 2 * tp / (2 * tp + fp + fn),
                }
            )
    frame = pd.DataFrame(output)
    pairs = []
    for diagnostic, group in frame.groupby("diagnostic"):
        values = group.set_index("model").macro_test_ap
        for model, control in CONTRASTS:
            pairs.append(
                {
                    "diagnostic": diagnostic,
                    "model": model,
                    "control": control,
                    "macro_delta_ap": values[model] - values[control],
                }
            )
    return frame, pd.DataFrame(pairs)


def edge_quality(manifest, plan):
    ids = {pid for f in plan["folds"]["a3_loho"] for pid in f["test_ids"]}
    counts = Counter()
    for row in manifest["rows"]:
        if row["project_id"] not in ids:
            continue
        projection = row["projection"]
        known, edges = projection["import_edges_known"], len(projection["edges"])
        state = "observed_edges" if edges else "confirmed_zero" if known else "unknown_empty"
        counts[row["category"], state] += 1
    return pd.DataFrame(
        [
            {"category": category, "edge_state": state, "projects": total}
            for (category, state), total in sorted(counts.items())
        ]
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--local", type=Path, default=LOCAL)
    parser.add_argument("--historical-oof", type=Path, required=True)
    parser.add_argument("--previous", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    plan_path = args.local / "plan-v1.json"
    plan = json.loads(plan_path.read_bytes())
    directory = args.local / "models-v1"
    run = json.loads((directory / "run.json").read_bytes())
    if hashlib.sha256(plan_path.read_bytes()).hexdigest() != run["plan_sha256"]:
        raise ValueError("План не соответствует выполненному обучению")
    previous = args.previous.read_bytes()
    if hashlib.sha256(previous).hexdigest() != plan["inputs_sha256"]["previous"]:
        raise ValueError("Исходный протокол D не совпадает с планом A3")
    frozen = json.loads(previous)
    reference = plan["folds"]["fixed_d_reference"]
    for old, new, expanded in zip(frozen["folds"], reference, plan["folds"]["fixed_d_expanded"], strict=True):
        if (
            old["test_ids"] != new["test_ids"]
            or new["test_ids"] != expanded["test_ids"]
            or old["train_ids"] != new["train_ids"]
            or not set(new["train_ids"]) <= set(expanded["train_ids"])
        ):
            raise ValueError("Нарушена сопоставимость исторических разбиений")
    historical = pd.read_csv(args.historical_oof, dtype={"project_id": str, "seed": str})
    manifest_raw = (args.local / "engineering-v1/manifest.json").read_bytes()
    if hashlib.sha256(manifest_raw).hexdigest() != plan["inputs_sha256"]["manifest"]:
        raise ValueError("Манифест изменился после обучения")
    manifest = json.loads(manifest_raw)
    labels = {r["project_id"]: int(r["outcome"] == "winner") for r in manifest["rows"]}
    ids = check_predictions(directory, plan, historical, labels)
    folds = pd.read_csv(directory / "fold_metrics.csv")
    values, pairs = sensitivity(folds)
    quality = edge_quality(manifest, plan)
    args.output.mkdir(parents=True, exist_ok=True)
    for name, frame in {
        "test_identity": ids,
        "madhacks_sensitivity": values,
        "madhacks_contrasts": pairs,
        "gnn_edge_quality": quality,
    }.items():
        frame.to_csv(args.output / f"{name}.csv", index=False, lineterminator="\n")
    print(values[["diagnostic", "model", "macro_test_ap"]].to_string(index=False))
    print(quality.to_string(index=False))


if __name__ == "__main__":
    main()
