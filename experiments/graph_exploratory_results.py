"""Построчные прогнозы и агрегированные метрики Exploratory D."""

from __future__ import annotations

from pathlib import Path

import pandas as pd

from hackathon_ml.evaluation.graph import KEY as KEY
from hackathon_ml.evaluation.graph import SPLIT_KEY as SPLIT_KEY
from hackathon_ml.evaluation.graph import fold_metrics as fold_metrics
from hackathon_ml.evaluation.graph import validate_predictions as validate_predictions


def learning_plot(losses: pd.DataFrame, path: Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    with plt.rc_context({"svg.hashsalt": "graph-exploratory-v1", "svg.fonttype": "none"}):
        fig, axes = plt.subplots(1, losses.event.nunique(), figsize=(11, 3.4), sharey=True)
        for (event, by_event), ax in zip(losses.groupby("event"), axes, strict=True):
            for method, by_model in by_event.groupby("model"):
                stats = by_model.groupby("epoch").train_bce.agg(["mean", "min", "max"])
                (line,) = ax.plot(stats.index, stats["mean"], label=method)
                ax.fill_between(stats.index, stats["min"], stats["max"], color=line.get_color(), alpha=0.12)
            ax.set(title=event, xlabel="Эпоха")
            ax.grid(alpha=0.21)
        axes[0].set_ylabel("Средняя BCE по обучающим проектам")
        handles, labels = axes[0].get_legend_handles_labels()
        fig.legend(
            handles, labels, loc="lower center", bbox_to_anchor=(0.5, 0.01), ncol=len(labels), frameon=False
        )
        fig.tight_layout(rect=(0, 0.13, 1, 1))
        fig.savefig(path, metadata={"Date": None})
        plt.close(fig)


def write_results(
    out: Path,
    raw: pd.DataFrame,
    fits: pd.DataFrame,
    losses: pd.DataFrame,
    threshold: float,
    *,
    folds: list[dict],
    labels: pd.Series,
    expected_runs: dict[str, tuple[str, ...]],
    test_only: tuple[str, ...] = (),
) -> None:
    """Проверяет полноту прогнозов и сохраняет исторически определённые агрегаты."""
    validate_predictions(raw, folds, labels, expected_runs, test_only=test_only)
    scored = raw.groupby(KEY, as_index=False, sort=True).score.mean()
    folds = fold_metrics(scored, SPLIT_KEY, threshold)
    per_seed = fold_metrics(raw, ["model", "seed", "event", "split"], threshold)
    macros = per_seed.groupby(["model", "seed", "split"], as_index=False).agg(
        macro_ap=("average_precision", "mean")
    )
    ap = folds.pivot(index=["model", "event"], columns="split", values="average_precision")
    by_model = (
        ap.groupby(level="model").mean().rename(columns={"train": "macro_train_ap", "test": "macro_test_ap"})
    )
    seed_stats = (
        macros[macros.split == "test"]
        .groupby("model")
        .macro_ap.agg(
            runs="count",
            seed_mean_macro_test_ap="mean",
            seed_sd_macro_test_ap="std",
            seed_min_macro_test_ap="min",
            seed_max_macro_test_ap="max",
        )
    )
    summary = (
        by_model.join(seed_stats).reset_index().sort_values("macro_test_ap", ascending=False, kind="stable")
    )
    for frame, name in (
        (raw.loc[raw.split == "test"], "oof_by_seed.csv"),
        (scored.loc[scored.split == "test"], "oof.csv"),
        (folds, "fold_metrics.csv"),
        (per_seed, "seed_fold_metrics.csv"),
        (macros, "seed_macro_ap.csv"),
        (summary, "summary.csv"),
        (fits, "fits.csv"),
        (losses, "learning_curves.csv"),
    ):
        frame.to_csv(out / name, index=False, lineterminator="\n", float_format="%.17g")
    learning_plot(losses, out / "learning.svg")
