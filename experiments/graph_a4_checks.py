"""Сверка публичных метрик с приватными прогнозами и повтор одного фолда A4."""

import argparse
from pathlib import Path

import graph_a4_study as study
import numpy as np
import pandas as pd
import torch
from graph_a4_study import (
    CLASSICAL,
    ROOT,
    SEEDS,
    assess,
    digest,
    load_inputs,
    prediction_frame,
    read_json,
    run_fold,
    subset_expanded,
    write_json,
)
from graph_a4_study import LOCAL as LOCAL
from graph_a4_study import PUBLIC as PUBLIC
from threadpoolctl import threadpool_limits

from hackathon_ml.evaluation.audit import grouped_average_precision as ranking_ap
from hackathon_ml.recipes import validate_recipe


def read(path):
    return pd.read_csv(path, dtype={"project_id": str, "seed": str}, converters={"score": float})


KEY = ["event", "model", "seed", "split", "project_id", "label"]


def compare(first, second):
    """Сверяет ключи прогнозов и возвращает максимальное отклонение оценок."""
    a, b = [df.set_index(KEY).score.sort_index() for df in (first, second)]
    if a.empty or not a.index.is_unique or not b.index.is_unique or not a.index.equals(b.index):
        raise ValueError("Ключи прогнозов пусты, повторяются или расходятся между сравниваемыми таблицами")
    if not np.isfinite(a.to_numpy()).all() or not np.isfinite(b.to_numpy()).all():
        raise ValueError("Сравниваемые прогнозы содержат неконечные оценки")
    return float((a - b).abs().max())


def main(*, historical: bool = False, local: Path | None = None):
    global LOCAL, PUBLIC
    if historical:
        if local is not None:
            raise ValueError("Историческая сверка использует прежние пути и SHA")
    else:
        if local is None:
            raise ValueError("Нужен новый --local либо явный --historical-recipe")
        LOCAL, PUBLIC = local.resolve(), local.resolve() / "study-results"
        if not LOCAL.is_relative_to(ROOT / "data") or LOCAL == (ROOT / "data/graph_a4").resolve():
            raise ValueError("Новая сверка должна использовать отдельный каталог внутри data/")
        study.LOCAL, study.PUBLIC = LOCAL, PUBLIC
        load_inputs.cache_clear()
    torch.use_deterministic_algorithms(True)
    torch.set_num_threads(1)
    plan, inputs, _, semantics, quality, project_q, means = load_inputs(historical=historical)
    locked = read_json(LOCAL / "study-plan.json")
    validate_recipe(locked, "A4", historical=historical)
    if (
        not historical
        and locked.get("batch_plan_sha256") != study.embeddings.load_batch_plan(LOCAL)["sha256"]
    ):
        raise ValueError("План корпусных батчей не соответствует зафиксированному A4")
    if digest(LOCAL / "study-plan.json") != read_json(PUBLIC / "run.json")["plan_sha256"]:
        raise ValueError("SHA-256 плана A4 не совпадает с опубликованным запуском")
    if locked["folds"] != plan["folds"]:
        raise ValueError("Разбиения A4 расходятся с планом A3")
    extraction_path = PUBLIC / "extraction.json" if historical else LOCAL / "summaries/extraction.json"
    for field, path in (
        ("implementation", ROOT / "experiments/graph_a4_study.py"),
        ("embeddings_implementation", ROOT / "scripts/graph_a4_embeddings.py"),
        ("extraction", extraction_path),
        ("inventory", LOCAL / "inventory.json"),
    ):
        if locked[field + "_sha256"] != digest(path):
            raise ValueError(f"Изменён зафиксированный вход A4: {field}")
    for key, expected in locked["project_embedding_sha256"].items():
        if digest(LOCAL / "projects" / (key + ".npz")) != expected:
            raise ValueError(f"Изменена проектная матрица эмбеддингов: {key}")

    results = {}
    raw = {s: read(LOCAL / f"predictions-{s}.csv") for s in locked["folds"]}
    for series, specs in locked["folds"].items():
        df = raw[series]
        if not (df.label == df.project_id.map(inputs.frame.is_winner)).all():
            raise ValueError(f"ID или метки прогнозов расходятся с исходными данными: {series}")
        summary, folds, seeds, _, ensemble = assess(df, specs)
        test = ensemble[ensemble.split == "test"]
        if test.duplicated(["model", "project_id"]).any():
            raise ValueError(f"Повторные OOF-прогнозы: {series}")
        if test.project_id.nunique() != (311 if series == "a3_loho" else 155):
            raise ValueError(f"Неполная тестовая когорта: {series}")
        for name, calculated in (("summary", summary), ("fold_metrics", folds), ("seed_fold_metrics", seeds)):
            saved = read(PUBLIC / f"{name}-{series}.csv").drop(columns="series")
            pd.testing.assert_frame_equal(saved, calculated, check_dtype=False, atol=1e-12, rtol=0)
        diffs = []
        for source, metrics, keys in [
            (ensemble, folds, ["model", "event", "split"]),
            (df, seeds, ["model", "event", "split", "seed"]),
        ]:
            reported = metrics.set_index(keys).average_precision
            for key, group in source.groupby(keys):
                diffs.append(abs(ranking_ap(group) - reported.loc[key]))
        if not diffs or not max(diffs) < 1e-12:
            raise ValueError(f"Независимый пересчёт AP не совпадает с метриками: {series}")
        events = folds[folds.split == "test"].pivot(
            index="event", columns="model", values="average_precision"
        )
        no_mad = read(PUBLIC / f"without_madhacks-{series}.csv").set_index("model")
        np.testing.assert_allclose(
            no_mad.macro_test_ap,
            events.drop(index="madhacks", errors="ignore").mean().loc[no_mad.index],
            atol=1e-12,
            rtol=0,
        )
        fits = read(PUBLIC / f"fits-{series}.csv")
        if fits.duplicated(["event", "model", "seed"]).any():
            raise ValueError(f"Повторные записи обучения: {series}")
        if (
            len(fits) != 36 * len(specs)
            or not fits.loc[fits.model.str.startswith("lr_"), "lr_converged"].all()
        ):
            raise ValueError(f"Не совпало число обучений или LR не достигла критерия остановки: {series}")
        if series == "a3_loho":
            parameters = read(PUBLIC / "model_parameters.csv")
            neural = fits[~fits.model.isin(CLASSICAL)]
            paired = neural.merge(parameters, on=["event", "model", "parameters"], validate="many_to_one")
            if not len(paired) == len(neural) == len(parameters) * len(SEEDS):
                raise ValueError("Параметры сетей не соответствуют всем событиям и seeds A4")
        for r in read(PUBLIC / f"macro_contrasts-{series}.csv").itertuples():
            delta = events[r.model] - events[r.control]
            if not abs(delta.mean() - r.macro_delta_ap) < 1e-12 or sum(delta > 0) != r.positive_events:
                raise ValueError(f"Не воспроизведён парный контраст: {series}/{r.model}/{r.control}")
        old = read(ROOT / f"data/graph_a3/models-v1/oof-{series}.csv")
        controls = {}
        for model in ["dummy", "lr_original", "gin", "pooling"]:
            controls[model] = compare(df[(df.model == model) & (df.split == "test")], old[old.model == model])
        results[series] = dict(
            ensemble_oof=len(test),
            checked_ap=len(diffs),
            max_ap_error=max(diffs),
            a3_max_score_difference=controls,
        )
    if (
        compare(raw["fixed_d_expanded"], subset_expanded(raw["a3_loho"], plan["folds"]["fixed_d_expanded"]))
        != 0
    ):
        raise ValueError("Расширенный D не совпадает с подмножеством прогнозов LOHO A4")

    # Повтор без загрузки контрольных точек. Первый внешний фолд основного протокола.
    spec = plan["folds"]["a3_loho"][0]
    rows, fits = [], []
    with threadpool_limits(limits=1):
        for stage in ("classical", "neural"):
            run_fold(inputs, spec, semantics, quality, project_q, means, rows, fits, stage=stage)
    if len(fits) != len(CLASSICAL) + 10 * len(SEEDS):
        raise ValueError("Повтор первого фолда дал неполный набор обучений")
    original = raw["a3_loho"]
    error = compare(prediction_frame(rows), original[original.event == spec["event"]])
    if not error <= 1e-7:
        raise ValueError(f"Повтор первого фолда превысил допуск прогнозов: {error}")
    results["repeat"] = dict(
        event=spec["event"], fits=len(fits), predictions=len(rows), max_score_error=error
    )
    parameters.assign(trained_in_a4=True).to_csv(
        PUBLIC / "model_parameters.csv", index=False, lineterminator="\n"
    )
    write_json(PUBLIC / "verification.json", results)
    print(results)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--historical-recipe", action="store_true")
    parser.add_argument("--local", type=Path)
    arguments = parser.parse_args()
    main(historical=arguments.historical_recipe, local=arguments.local)
