"""Общие контракты прогнозов и таблиц графовых экспериментов."""

from __future__ import annotations

import numpy as np
import pandas as pd

from .metrics import classification_metrics

KEY = ["model", "event", "split", "project_id", "label"]


SPLIT_KEY = ["model", "event", "split"]


def fold_metrics(predictions: pd.DataFrame, keys: list[str], threshold: float) -> pd.DataFrame:
    """Считает метрики каждой заданной группы с графовым порогом p >= threshold."""
    rows = []
    for key, group in predictions.groupby(keys, sort=True):
        y = group.label.to_numpy()
        p = group.score.to_numpy()
        rows.append(
            {
                **dict(zip(keys, key, strict=True)),
                "n": len(y),
                "winners": y.sum(),
                **classification_metrics(y, p >= threshold, p),
            }
        )
    return pd.DataFrame(rows)


def validate_predictions(
    raw: pd.DataFrame,
    folds: list[dict],
    labels: pd.Series,
    expected_runs: dict[str, tuple[str, ...]],
    *,
    test_only: tuple[str, ...] = (),
) -> None:
    """Проверяет все ожидаемые группы и точные ID/метки до расчёта агрегатов."""
    required = {"model", "event", "seed", "split", "project_id", "label", "score"}
    if not required.issubset(raw.columns) or raw.empty or raw[list(required)].isna().any().any():
        raise ValueError("Таблица прогнозов пуста, содержит пропуски или не имеет обязательных полей")
    if not labels.index.is_unique or labels.empty or not labels.isin([0, 1]).all():
        raise ValueError("Эталонные ID должны быть уникальны, метки — бинарны")
    if not expected_runs or not set(test_only) <= set(expected_runs):
        raise ValueError("Не задан корректный ожидаемый набор моделей")
    if any(
        not seeds or len(set(seeds)) != len(seeds) or any(not isinstance(s, str) for s in seeds)
        for seeds in expected_runs.values()
    ):
        raise ValueError("Ожидаемые seeds задаются непустыми наборами различных строк")
    if (
        not raw.label.isin([0, 1]).all()
        or not np.isfinite(raw.score).all()
        or not raw.score.between(0, 1).all()
    ):
        raise ValueError("Метки должны быть бинарными, оценки — конечными вероятностями")
    if raw.duplicated(["model", "event", "seed", "split", "project_id"]).any():
        raise ValueError("Найдены повторные прогнозы для одного проекта")
    expected_ids = {}
    test_ids = set()
    for spec in folds:
        event = spec.get("heldout_event", spec.get("event"))
        if not isinstance(event, str) or (event, "test") in expected_ids:
            raise ValueError("События ожидаемых разбиений отсутствуют или повторяются")
        for split in ("train", "test"):
            ids = spec[f"{split}_ids"]
            if not ids or len(set(ids)) != len(ids) or not set(ids) <= set(labels.index):
                raise ValueError(f"Некорректные ожидаемые ID: {event}/{split}")
            expected_ids[event, split] = set(ids)
        current_test = expected_ids[event, "test"]
        if expected_ids[event, "train"] & current_test or test_ids & current_test:
            raise ValueError("Обучающие и тестовые ID пересекаются либо тест повторяется между фолдами")
        test_ids.update(current_test)
    if not expected_ids:
        raise ValueError("Не заданы ожидаемые фолды")
    expected_groups = {
        (model, seed, event, split)
        for model, seeds in expected_runs.items()
        for seed in seeds
        for event, split in expected_ids
        if split == "test" or model not in test_only
    }
    groups = ["model", "seed", "event", "split"]
    # Seed имеет строковый формат и в CSV; нормализация нужна только для проверки.
    checked = raw.assign(seed=raw.seed.astype(str))
    if checked.duplicated([*groups, "project_id"]).any():
        raise ValueError("Найдены повторные прогнозы после нормализации seed")
    observed = set(checked[groups].itertuples(index=False, name=None))
    if observed != expected_groups:
        missing, extra = expected_groups - observed, observed - expected_groups
        raise ValueError(
            f"Неполный набор групп модель/seed/событие/часть: нет {sorted(missing)}, лишние {sorted(extra)}"
        )
    for (model, seed, event, split), rows in checked.groupby(groups):
        if set(rows.project_id) != expected_ids[event, split]:
            raise ValueError(f"ID прогнозов расходятся с разбиением: {model}/{seed}/{event}/{split}")
        if not (rows.label == rows.project_id.map(labels)).all():
            raise ValueError(f"Метки прогнозов расходятся с источником: {model}/{seed}/{event}/{split}")


def prediction_frame(rows: list) -> pd.DataFrame:
    columns = ["model", "event", "seed", "split", "project_id", "label", "score"]
    return pd.DataFrame(rows, columns=columns)


def fit_frame(rows: list) -> pd.DataFrame:
    columns = ["model", "event", "seed", "parameters", "fit_seconds", "lr_iterations", "lr_converged"]
    return pd.DataFrame(rows, columns=columns)


def subset_expanded(predictions: pd.DataFrame, specs: list[dict]) -> pd.DataFrame:
    """Оставляет исторический train и общие тестовые ID парного сравнения A3."""
    pieces = []
    for spec in specs:
        group = predictions[predictions.event == spec["event"]]
        pieces.append(group[(group.split == "train") | group.project_id.isin(spec["test_ids"])])
    return pd.concat(pieces, ignore_index=True)
