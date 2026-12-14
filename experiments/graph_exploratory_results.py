"""Построчные прогнозы и агрегированные метрики Exploratory D."""
from __future__ import annotations

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from hackathon_ml.evaluation.metrics import classification_metrics

KEY = ["model", "event", "split", "project_id", "label"]
SPLIT_KEY = ["model", "event", "split"]


def fold_metrics(predictions: pd.DataFrame, keys: list[str], threshold: float) -> pd.DataFrame:
    rows = []
    for key, group in predictions.groupby(keys, sort=True):
        y = group.label.to_numpy()
        p = group.score.to_numpy()
        rows.append({**dict(zip(keys, key, strict=True)), "n": len(y), "winners": y.sum(),
                     **classification_metrics(y, p >= threshold, p)})
    return pd.DataFrame(rows)


def learning_plot(losses: pd.DataFrame, path: Path) -> None:
    with plt.rc_context({"svg.hashsalt": "graph-exploratory-v1", "svg.fonttype": "none"}):
        fig, axes = plt.subplots(1, losses.event.nunique(), figsize=(11, 3.4), sharey=True)
        for (event, by_event), ax in zip(losses.groupby("event"), axes, strict=True):
            for method, by_model in by_event.groupby("model"):
                stats = by_model.groupby("epoch").train_bce.agg(["mean", "min", "max"])
                line, = ax.plot(stats.index, stats["mean"], label=method)
                ax.fill_between(stats.index, stats["min"], stats["max"], color=line.get_color(), alpha=.12)
            ax.set(title=event, xlabel="Эпоха")
            ax.grid(alpha=.21)
        axes[0].set_ylabel("Средняя BCE по обучающим проектам")
        handles, labels = axes[0].get_legend_handles_labels()
        fig.legend(handles, labels, loc="lower center", bbox_to_anchor=(.5, .01), ncol=len(labels), frameon=False)
        fig.tight_layout(rect=(0, .13, 1, 1))
        fig.savefig(path, metadata={"Date": None})
        plt.close(fig)


def validate_predictions(
    raw: pd.DataFrame, folds: list[dict], labels: pd.Series,
    expected_runs: dict[str, tuple[str, ...]], *, test_only: tuple[str, ...] = (),
) -> None:
    """Проверяет все ожидаемые группы и точные ID/метки до расчёта агрегатов."""
    required = {"model", "event", "seed", "split", "project_id", "label", "score"}
    if not required.issubset(raw.columns) or raw.empty or raw[list(required)].isna().any().any():
        raise ValueError("Таблица прогнозов пуста, содержит пропуски или не имеет обязательных полей")
    if not labels.index.is_unique or labels.empty or not labels.isin([0, 1]).all():
        raise ValueError("Эталонные ID должны быть уникальны, метки — бинарны")
    if not expected_runs or not set(test_only) <= set(expected_runs):
        raise ValueError("Не задан корректный ожидаемый набор моделей")
    if any(not seeds or len(set(seeds)) != len(seeds) or any(not isinstance(s, str) for s in seeds)
           for seeds in expected_runs.values()):
        raise ValueError("Ожидаемые seeds задаются непустыми наборами различных строк")
    if not raw.label.isin([0, 1]).all() or not np.isfinite(raw.score).all() or not raw.score.between(0, 1).all():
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
    expected_groups = {(model, seed, event, split)
                       for model, seeds in expected_runs.items() for seed in seeds
                       for event, split in expected_ids if split == "test" or model not in test_only}
    groups = ["model", "seed", "event", "split"]
    # Seed имеет строковый формат и в CSV; нормализация нужна только для проверки.
    checked = raw.assign(seed=raw.seed.astype(str))
    if checked.duplicated([*groups, "project_id"]).any():
        raise ValueError("Найдены повторные прогнозы после нормализации seed")
    observed = set(checked[groups].itertuples(index=False, name=None))
    if observed != expected_groups:
        missing, extra = expected_groups - observed, observed - expected_groups
        raise ValueError(f"Неполный набор групп модель/seed/событие/часть: нет {sorted(missing)}, лишние {sorted(extra)}")
    for (model, seed, event, split), rows in checked.groupby(groups):
        if set(rows.project_id) != expected_ids[event, split]:
            raise ValueError(f"ID прогнозов расходятся с разбиением: {model}/{seed}/{event}/{split}")
        if not (rows.label == rows.project_id.map(labels)).all():
            raise ValueError(f"Метки прогнозов расходятся с источником: {model}/{seed}/{event}/{split}")


def write_results(
    out: Path, raw: pd.DataFrame, fits: pd.DataFrame, losses: pd.DataFrame, threshold: float, *,
    folds: list[dict], labels: pd.Series, expected_runs: dict[str, tuple[str, ...]],
    test_only: tuple[str, ...] = (),
) -> None:
    """Проверяет полноту прогнозов и сохраняет исторически определённые агрегаты."""
    validate_predictions(raw, folds, labels, expected_runs, test_only=test_only)
    scored = raw.groupby(KEY, as_index=False, sort=True).score.mean()
    folds = fold_metrics(scored, SPLIT_KEY, threshold)
    per_seed = fold_metrics(raw, ["model", "seed", "event", "split"], threshold)
    macros = (per_seed.groupby(["model", "seed", "split"], as_index=False)
              .agg(macro_ap=("average_precision", "mean")))
    ap = folds.pivot(index=["model", "event"], columns="split", values="average_precision")
    by_model = ap.groupby(level="model").mean().rename(columns={"train": "macro_train_ap", "test": "macro_test_ap"})
    seed_stats = macros[macros.split == "test"].groupby("model").macro_ap.agg(
        runs="count", seed_mean_macro_test_ap="mean", seed_sd_macro_test_ap="std",
        seed_min_macro_test_ap="min", seed_max_macro_test_ap="max")
    summary = by_model.join(seed_stats).reset_index().sort_values("macro_test_ap", ascending=False, kind="stable")
    for frame, name in ((raw.loc[raw.split == "test"], "oof_by_seed.csv"),
                        (scored.loc[scored.split == "test"], "oof.csv"),
                        (folds, "fold_metrics.csv"), (per_seed, "seed_fold_metrics.csv"),
                        (macros, "seed_macro_ap.csv"), (summary, "summary.csv"),
                        (fits, "fits.csv"), (losses, "learning_curves.csv")):
        frame.to_csv(out / name, index=False, lineterminator="\n", float_format="%.17g")
    learning_plot(losses, out / "learning.svg")
