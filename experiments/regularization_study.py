"""Вложенный выбор признаков и L2. Проверка шага GD по обучающей выборке."""

from __future__ import annotations

import argparse
import hashlib
import warnings
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score
from threadpoolctl import threadpool_limits

from hackathon_ml.data.baseline import load_data
from hackathon_ml.data.snapshot import REVISION
from hackathon_ml.evaluation.metrics import classification_metrics
from hackathon_ml.evaluation.splits import split_event
from hackathon_ml.features.metadata import METADATA_FEATURES, encode_metadata_fold
from hackathon_ml.features.technology import encode_technology_fold
from hackathon_ml.logistic_regression import NumpyLogisticRegression, loss_and_gradients

ROOT = Path(__file__).resolve().parents[1]
COMPACT_METADATA = (
    "description_words",
    "tagline_words",
    "unique_github_repositories",
    "readme_content_present",
    "video_link_present",
)
# Сетка задана до внешней оценки. При равенстве выбирается контроль.
C_VALUES = (1.0, 0.1, 10.0)
VARIANTS = ("control", "compact", "compact_min_df3")
GD_STEPS = (0.1, 0.2, 0.5, 1.0)


def build_variants(train: pd.DataFrame, validation: pd.DataFrame) -> tuple[dict, np.ndarray]:
    """Строит три представления. Словарь, частоты и масштабы определяются только по train."""
    tags_train, tags_validation, _, _ = encode_technology_fold(train, validation)
    meta_train, meta_validation, _ = encode_metadata_fold(train, validation)
    frequencies = tags_train[:, :-1].sum(axis=0)
    compact = [METADATA_FEATURES.index(name) for name in COMPACT_METADATA]
    # Счётчик учитывает и теги, чьи индикаторы исключены как редкие.
    keep = np.r_[frequencies >= 3, True]
    return {
        "control": (
            np.column_stack((tags_train, meta_train)),
            np.column_stack((tags_validation, meta_validation)),
        ),
        "compact": (
            np.column_stack((tags_train, meta_train[:, compact])),
            np.column_stack((tags_validation, meta_validation[:, compact])),
        ),
        "compact_min_df3": (
            np.column_stack((tags_train[:, keep], meta_train[:, compact])),
            np.column_stack((tags_validation[:, keep], meta_validation[:, compact])),
        ),
    }, frequencies


def fit_reference(X: np.ndarray, y: np.ndarray, C: float) -> tuple[LogisticRegression, bool]:
    """Обучает L-BFGS и отдельно возвращает признак достижения критерия остановки."""
    model = LogisticRegression(C=C, solver="lbfgs", max_iter=1000, tol=1e-8, random_state=0)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        model.fit(X, y)
    return model, not any(issubclass(w.category, ConvergenceWarning) for w in caught)


def choose_candidate(scores: pd.DataFrame) -> dict:
    """Выбирает успешно обученную конфигурацию с наибольшим средним AP внутренней валидации."""
    candidates = []
    for (variant, C), group in scores.groupby(["variant", "C"], sort=False):
        if group.converged.all():
            candidates.append({"variant": variant, "C": C, "mean_inner_ap": group.validation_ap.mean()})
    if not candidates:
        raise RuntimeError("Во внутренней валидации нет полностью сошедшегося кандидата")
    candidates.sort(key=lambda row: (VARIANTS.index(row["variant"]), C_VALUES.index(row["C"])))
    best = max(row["mean_inner_ap"] for row in candidates)
    return next(row for row in candidates if row["mean_inner_ap"] >= best - 1e-12)


def run_study(output: Path) -> pd.DataFrame:
    """На внешнем тесте сравнивает фиксированный контроль и вариант, выбранный внутри обучения."""
    data, _ = load_data(
        ROOT / f"data/raw/devpost-hacks-{REVISION}.jsonl", ROOT / "data/processed/analytical_projects.csv"
    )
    output.mkdir(parents=True, exist_ok=True)
    inner_rows, selections, outer_rows = [], [], []
    with threadpool_limits(limits=1):
        for heldout in sorted(data.hackathon.unique()):
            train, test = split_event(data, heldout)
            current = []
            for inner_event in sorted(train.hackathon.unique()):
                inner_train, validation = split_event(train, inner_event)
                # Это защита от утечки, поэтому она должна работать и при python -O.
                if heldout in set(inner_train.hackathon) | set(validation.hackathon):
                    raise ValueError("Внешнее тестовое событие попало во внутреннюю валидацию")
                matrices, frequencies = build_variants(inner_train, validation)
                for variant in VARIANTS:
                    X, V = matrices[variant]
                    tag_frequencies = (
                        frequencies[frequencies >= 3] if variant == "compact_min_df3" else frequencies
                    )
                    for C in C_VALUES:
                        model, converged = fit_reference(X, inner_train.is_winner.to_numpy(), C)
                        weights = model.coef_[0, : len(tag_frequencies)]
                        tag_norm_squared = float(np.dot(weights, weights))
                        rare_norm_squared = float(
                            np.dot(weights[tag_frequencies <= 2], weights[tag_frequencies <= 2])
                        )
                        current.append(
                            {
                                "heldout_hackathon": heldout,
                                "inner_event": inner_event,
                                "variant": variant,
                                "C": C,
                                "n_train": len(inner_train),
                                "n_validation": len(validation),
                                "n_features": X.shape[1],
                                "converged": converged,
                                "validation_ap": average_precision_score(
                                    validation.is_winner, model.predict_proba(V)[:, 1]
                                ),
                                "train_ap": average_precision_score(
                                    inner_train.is_winner, model.predict_proba(X)[:, 1]
                                ),
                                "train_tag_count": len(frequencies),
                                "retained_tags": len(tag_frequencies),
                                "singleton_tag_share": float(np.mean(frequencies == 1)),
                                "rare_le2_tag_share": float(np.mean(frequencies <= 2)),
                                "tag_coefficient_norm": np.sqrt(tag_norm_squared),
                                "rare_coefficient_norm": np.sqrt(rare_norm_squared),
                                "rare_squared_norm_fraction": rare_norm_squared / tag_norm_squared
                                if tag_norm_squared
                                else 0.0,
                            }
                        )
            inner_rows.extend(current)
            choice = choose_candidate(pd.DataFrame(current))
            selections.append({"heldout_hackathon": heldout, "inner_folds": 7, **choice})
            pd.DataFrame(selections).to_csv(output / "selected_config.csv", index=False)
            matrices, _ = build_variants(train, test)
            for strategy, variant, C in [
                ("control", "control", 1.0),
                ("nested_selected", choice["variant"], choice["C"]),
            ]:
                X, T = matrices[variant]
                model, converged = fit_reference(X, train.is_winner.to_numpy(), C)
                scores = model.predict_proba(T)[:, 1]
                outer_rows.append(
                    {
                        "heldout_hackathon": heldout,
                        "strategy": strategy,
                        "variant": variant,
                        "C": C,
                        "l2": 1 / (C * len(train)),
                        "n_train": len(train),
                        "n_test": len(test),
                        "n_features": X.shape[1],
                        "converged": converged,
                        "train_ap": average_precision_score(train.is_winner, model.predict_proba(X)[:, 1]),
                        **classification_metrics(test.is_winner, (scores > 0.5).astype(int), scores),
                        "test_ids_sha256": hashlib.sha256("\n".join(test.project_id).encode()).hexdigest(),
                    }
                )
            print(f"{heldout}: inner выбрал {choice['variant']}, C={choice['C']}", flush=True)
        train_gd_probe(data, output)
    folds = pd.DataFrame(outer_rows)
    summaries = []
    for strategy, group in folds.groupby("strategy", sort=False):
        tp, fp, fn = group.true_positive.sum(), group.false_positive.sum(), group.false_negative.sum()
        summaries.append(
            {
                "strategy": strategy,
                "macro_train_ap": group.train_ap.mean(),
                "macro_test_ap": group.average_precision.mean(),
                "macro_precision": group.precision.mean(),
                "macro_recall": group.recall.mean(),
                "macro_f1": group.f1.mean(),
                "pooled_precision": tp / (tp + fp) if tp + fp else 0.0,
                "pooled_recall": tp / (tp + fn),
                "pooled_f1": 2 * tp / (2 * tp + fp + fn),
                "converged_folds": int(group.converged.sum()),
            }
        )
    summary = pd.DataFrame(summaries)
    for name, frame in [
        ("fold_metrics.csv", folds),
        ("summary.csv", summary),
        ("inner_scores.csv", pd.DataFrame(inner_rows)),
    ]:
        frame.to_csv(output / name, index=False)
    return summary


def train_gd_probe(data: pd.DataFrame, output: Path) -> None:
    """Сравнивает шаги NumPy по одной заранее выбранной внешней обучающей выборке."""
    heldout = sorted(data.hackathon.unique())[0]
    train = data.loc[data.hackathon != heldout].reset_index(drop=True)
    matrices, _ = build_variants(train, train)
    X = matrices["control"][0]
    y = train.is_winner.to_numpy()
    reference, _ = fit_reference(X, y, 1.0)
    l2 = 1 / len(train)
    reference_loss = loss_and_gradients(X, y, reference.coef_[0], float(reference.intercept_[0]), l2)[0]
    bound = (np.square(X).sum() / len(train) + 1) / 4 + l2
    rows, histories = [], []
    for step in GD_STEPS:
        model = NumpyLogisticRegression(learning_rate=step, max_iter=5000, tol=1e-8, l2=l2)
        started = perf_counter()
        try:
            model.fit(X, y)
            loss, gradient, bias_gradient = loss_and_gradients(
                X, y, model.coef_[0], float(model.intercept_[0]), l2
            )
            increases = int((np.diff(model.loss_history_) > 1e-12).sum())
            rows.append(
                {
                    "learning_rate": step,
                    "finite": True,
                    "train_objective": loss,
                    "objective_gap": loss - reference_loss,
                    "gradient_norm": float(np.hypot(np.linalg.norm(gradient), bias_gradient)),
                    "n_iter": model.n_iter_,
                    "converged": model.converged_,
                    "stop_reason": model.stop_reason_,
                    "loss_increases": increases,
                    "last_loss_change": abs(model.loss_history_[-1] - model.loss_history_[-2]),
                    "fit_seconds": perf_counter() - started,
                    "smoothness_bound": bound,
                    "certified_step_le_inverse_bound": step * bound <= 1,
                    "excluded_event": heldout,
                    "n_train": len(train),
                    "reference_objective": reference_loss,
                }
            )
            histories.extend(
                {"learning_rate": step, "iteration": i, "objective": value}
                for i, value in enumerate(model.loss_history_)
            )
        except ValueError:
            rows.append({"learning_rate": step, "finite": False, "stop_reason": "numerical_failure"})
    # Среди конечных траекторий без роста выбирается наименьшее значение потерь на обучении.
    eligible = [r for r in rows if r["finite"] and r["loss_increases"] == 0]
    selected_step = min(eligible, key=lambda r: r["train_objective"])["learning_rate"] if eligible else None
    for row in rows:
        row["selected_on_train"] = row["learning_rate"] == selected_step
    pd.DataFrame(rows).to_csv(output / "gd_steps.csv", index=False)
    pd.DataFrame(histories).to_csv(output / "gd_loss_history.csv", index=False)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=ROOT / "results/regularization_study")
    args = parser.parse_args()
    print(run_study(args.output_dir.resolve()).to_string(index=False), flush=True)
