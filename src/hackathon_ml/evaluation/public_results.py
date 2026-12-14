"""Проверка форматов и согласованности опубликованных агрегатов без исходных данных."""

import csv
import json
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np
import pandas as pd

TOLERANCE = 1e-12
# Это опубликованные серии, а не конфигурация обучения новых моделей.
COMPARISONS = (
    ("logistic_regression", ("model",), 2, 8, "comparison_results.csv"),
    ("metadata_comparison", ("features", "model"), 4, 8, "fold_metrics.csv"),
    ("regularization_study", ("strategy",), 2, 8, "fold_metrics.csv"),
    ("graph_exploratory", ("model",), 10, 3, "fold_metrics.csv"),
    ("graph_d2/ablation", ("model",), 6, 3, "fold_metrics.csv"),
    ("graph_d2/sensitivity", ("model",), 10, 7, "fold_metrics.csv"),
    ("graph_d2/symbols", ("model",), 3, 3, "fold_metrics.csv"),
    (
        "graph_a3",
        ("series", "model"),
        24,
        {"a3_loho": 7, "fixed_d_reference": 3, "fixed_d_expanded": 3},
        "fold_metrics.csv",
    ),
    ("graph_a4", ("model",), 16, 7, "fold_metrics-a3_loho.csv"),
    ("graph_a4", ("model",), 16, 3, "fold_metrics-fixed_d_reference.csv"),
    ("graph_a4", ("model",), 16, 3, "fold_metrics-fixed_d_expanded.csv"),
)


def _check_formats(root: Path) -> dict[str, int]:
    counts = {"csv": 0, "json": 0, "svg": 0}
    for path in sorted(root.rglob("*")):
        kind = path.suffix.removeprefix(".")
        if not path.is_file() or kind not in counts:
            continue
        try:
            if kind == "csv":
                with path.open(encoding="utf-8-sig", newline="") as stream:
                    rows = csv.reader(stream, strict=True)
                    header = next(rows)
                    if not header or len(set(header)) != len(header):
                        raise ValueError("Пустые или повторные заголовки CSV")
                    if any(len(row) != len(header) for row in rows):
                        raise ValueError("Не совпадает число столбцов CSV")
            elif kind == "json":
                json.loads(path.read_bytes())
            else:
                ET.parse(path)
        except (ValueError, StopIteration, csv.Error, ET.ParseError) as error:
            raise ValueError(f"Повреждён артефакт {path.relative_to(root)}: {error}") from error
        counts[kind] += 1
    return counts


def _check_summary(
    folder: Path,
    keys: tuple[str, ...],
    rows: int,
    events: int | dict[str, int],
    fold_file: str,
) -> dict:
    summary_file = (
        fold_file.replace("fold_metrics", "summary")
        if fold_file.startswith("fold_metrics-")
        else "summary.csv"
    )
    summary, folds = pd.read_csv(folder / summary_file), pd.read_csv(folder / fold_file)
    key_columns = list(keys)
    event = "event" if "event" in folds else "heldout_hackathon"
    identity = [*key_columns, event, *(["split"] if "split" in folds else [])]
    if len(summary) != rows or summary.duplicated(key_columns).any() or folds.duplicated(identity).any():
        raise ValueError(f"Неполный набор вариантов или повторные метрики: {folder.name}/{summary_file}")
    for key, group in folds.groupby(key_columns):
        expected = events[key[0]] if isinstance(events, dict) else events
        if group[event].nunique() != expected:
            raise ValueError(f"Неполный набор событий: {folder.name}/{key}")
        if "split" in folds:
            splits = {"test"} if key[-1] == "gin_test_no_edges" else {"train", "test"}
            if any(set(part.split) != splits for _, part in group.groupby(event)):
                raise ValueError(f"Неполные train/test-метрики: {folder.name}/{key}")
    if not np.isfinite(folds.average_precision).all() or not folds.average_precision.between(0, 1).all():
        raise ValueError(f"Некорректная AP: {folder.name}/{fold_file}")
    if "split" in folds:
        calculated = folds.pivot(index=[*key_columns, event], columns="split", values="average_precision")
        calculated = (
            calculated.groupby(level=key_columns)
            .mean()
            .rename(columns={"train": "macro_train_ap", "test": "macro_test_ap"})
        )
        test = folds.loc[folds.split == "test"]
    else:
        calculated = folds.groupby(key_columns)[["train_ap", "average_precision"]].mean()
        calculated = calculated.rename(
            columns={"train_ap": "macro_train_ap", "average_precision": "macro_test_ap"}
        )
        test = folds
    actual = summary.set_index(key_columns).sort_index()
    calculated = calculated.sort_index()
    if not actual.index.equals(calculated.index):
        raise ValueError(f"Варианты сводки не совпадают с фолдами: {folder.name}/{summary_file}")
    errors = []
    for column in ("macro_train_ap", "macro_test_ap"):
        a, b = actual[column].to_numpy(dtype=float), calculated[column].to_numpy(dtype=float)
        if not np.allclose(a, b, atol=TOLERANCE, rtol=0, equal_nan=True):
            raise ValueError(f"Не совпала {column}: {folder.name}/{summary_file}")
        errors.extend(np.abs(a - b)[np.isfinite(a - b)].tolist())
    if "pooled_f1" in actual:
        counts = (
            test.groupby(key_columns)[["true_positive", "false_positive", "false_negative"]]
            .sum()
            .loc[actual.index]
        )
        tp, fp, fn = counts.true_positive, counts.false_positive, counts.false_negative
        pooled = {
            "pooled_precision": tp / (tp + fp),
            "pooled_recall": tp / (tp + fn),
            "pooled_f1": 2 * tp / (2 * tp + fp + fn),
        }
        for column, values in pooled.items():
            if not np.allclose(actual[column], values.fillna(0), atol=TOLERANCE, rtol=0):
                raise ValueError(f"Не совпала {column}: {folder.name}/{summary_file}")
    return {"table": f"{folder.name}/{summary_file}", "rows": len(actual), "max_ap_error": max(errors)}


def verify_public_results(root: Path) -> dict:
    """Сверяет агрегаты; не подтверждает исходные метки, OOF или исторический код."""
    if not root.is_dir():
        raise FileNotFoundError(f"Нет каталога опубликованных результатов: {root}")
    counts = _check_formats(root)
    comparisons = []
    try:
        for folder, keys, rows, events, filename in COMPARISONS:
            comparisons.append(_check_summary(root / folder, keys, rows, events, filename))
        baseline = pd.read_csv(root / "baseline/technology_baseline_results.csv")
        if (
            len(baseline) != 16
            or baseline.duplicated(["model", "heldout_hackathon"]).any()
            or set(baseline.model) != {"dummy_prior", "logistic_regression"}
        ):
            raise ValueError("Неполный исторический технологический baseline")
        for _, group in baseline.groupby("model"):
            if (
                group.n_test.sum() != 2161
                or group.test_winners.sum() != 363
                or group.heldout_hackathon.nunique() != 8
            ):
                raise ValueError("Изменился состав исторического baseline")
        dummy = baseline.loc[baseline.model == "dummy_prior"]
        if not np.allclose(dummy.average_precision, dummy.winner_share, atol=TOLERANCE, rtol=0):
            raise ValueError("AP постоянного прогноза не равна доле победителей события")
    except (KeyError, pd.errors.ParserError) as error:
        raise ValueError(f"Неверная схема опубликованных метрик: {error}") from error
    return {
        "scope": "Публичные агрегаты; исходники, метки и построчные прогнозы не проверены",
        "files": counts,
        "comparisons": comparisons,
    }
