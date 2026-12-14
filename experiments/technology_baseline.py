#!/usr/bin/env python3
"""Технологический baseline с удержанием одного хакатона целиком.

Читает локальные данные, обучает DummyClassifier и LogisticRegression,
сохраняет метрики, коэффициенты и ошибки классификации. Сетевых запросов нет.
"""

from __future__ import annotations

import argparse
import csv
import json
import warnings
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd
import sklearn
from sklearn.dummy import DummyClassifier
from sklearn.linear_model import LogisticRegression

from hackathon_ml.data.baseline import EXPECTED_ROWS
from hackathon_ml.data.baseline import load_data as load_baseline_data
from hackathon_ml.data.snapshot import REVISION
from hackathon_ml.evaluation.metrics import classification_metrics
from hackathon_ml.evaluation.splits import split_event
from hackathon_ml.features.technology import encode_technology_fold

ROOT = Path(__file__).resolve().parents[1]
PINNED_JSONL = ROOT / "data" / "raw" / f"devpost-hacks-{REVISION}.jsonl"
ANALYTICAL_CSV = ROOT / "data" / "processed" / "analytical_projects.csv"
RESULTS_CSV = ROOT / "results" / "baseline" / "technology_baseline_results.csv"
COEFFICIENTS_CSV = ROOT / "results" / "baseline" / "technology_baseline_coefficients.csv"
TAG_SUMMARY_CSV = ROOT / "results" / "baseline" / "technology_tag_summary.csv"
TAG_SCREEN_CSV = ROOT / "results" / "baseline" / "technology_tag_screening.csv"
ERRORS_CSV = ROOT / "data" / "processed" / "technology_baseline_errors.csv"


def write_csv(path: Path, rows: list[dict], columns: list[str]) -> None:
    """Записывает UTF-8 CSV с заголовком, в том числе для пустого результата."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=columns, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def load_data() -> tuple[pd.DataFrame, dict]:
    """Загружает проверенную выборку по прежним путям эксперимента."""
    return load_baseline_data(PINNED_JSONL, ANALYTICAL_CSV)


def summarize_tags(data: pd.DataFrame) -> tuple[list[dict], list[dict], dict]:
    """Считает частоты технологий и результаты проверки подозрительных тегов."""
    technology_counts = Counter()
    technology_winners = Counter()
    technology_non_winners = Counter()
    suspicious_counts = Counter()
    suspicious_winners = Counter()
    suspicious_non_winners = Counter()
    for row in data.itertuples(index=False):
        for tag in row.technology_tags:
            technology_counts[tag] += 1
            if row.is_winner:
                technology_winners[tag] += 1
            else:
                technology_non_winners[tag] += 1
        for tag in row.outcome_like_tags:
            suspicious_counts[tag] += 1
            if row.is_winner:
                suspicious_winners[tag] += 1
            else:
                suspicious_non_winners[tag] += 1

    winners = int(data["is_winner"].sum())
    non_winners = len(data) - winners
    tag_summary = []
    for tag, projects in technology_counts.most_common():
        tag_summary.append(
            {
                "technology": tag,
                "projects": projects,
                "winner_projects": technology_winners[tag],
                "non_winner_projects": technology_non_winners[tag],
                "winner_prevalence": technology_winners[tag] / winners,
                "non_winner_prevalence": technology_non_winners[tag] / non_winners,
            }
        )
    screen_summary = [
        {
            "suspicious_tag": tag,
            "projects": count,
            "winner_projects": suspicious_winners[tag],
            "non_winner_projects": suspicious_non_winners[tag],
            "excluded_from_features": True,
        }
        for tag, count in sorted(suspicious_counts.items())
    ]
    stats = {
        "unique_technology_tags": len(technology_counts),
        "technology_tag_entries": sum(technology_counts.values()),
        "suspicious_tags": len(suspicious_counts),
        "projects_with_suspicious_tags": int(data["outcome_like_tags"].map(bool).sum()),
        "suspicious_tag_entries": sum(suspicious_counts.values()),
        "non_string_tag_entries": int(data["non_string_tag_entries"].sum()),
        "punctuation_only_tag_entries": int(data["punctuation_only_tag_entries"].sum()),
        "technology_count_mean": float(data["technology_count"].mean()),
        "technology_count_median": float(data["technology_count"].median()),
        "zero_technology_projects": int((data["technology_count"] == 0).sum()),
        "top_tags": tag_summary[:10],
        "outcome_like_tag_summary": screen_summary,
    }
    return tag_summary, screen_summary, stats


def fit_one_fold(
    data: pd.DataFrame,
    heldout_event: str,
    coefficient_rows: list[dict],
    error_rows: list[dict],
    prediction_rows: list[dict],
    warning_rows: list[dict],
) -> list[dict]:
    """Обучает две модели на остальных событиях и оценивает удержанное событие."""
    train, test = split_event(data, heldout_event)
    x_train, x_test, encoder, unseen_counts = encode_technology_fold(train, test)
    y_train = train["is_winner"].to_numpy(dtype="int8")
    y_test = test["is_winner"].to_numpy(dtype="int8")

    # Обе модели получают одни train/test. Настройки и порог по test не подбираются.
    models = {
        "dummy_prior": DummyClassifier(strategy="prior"),
        "logistic_regression": LogisticRegression(max_iter=1000, random_state=0),
    }
    fold_results = []
    predictions_by_model = {}
    for model_name, model in models.items():
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            model.fit(x_train, y_train)
        for warning in caught:
            warning_rows.append(
                {
                    "heldout_hackathon": heldout_event,
                    "model": model_name,
                    "warning_category": type(warning.message).__name__,
                    "warning": str(warning.message),
                }
            )
        predictions = model.predict(x_test)
        class_one_index = list(model.classes_).index(1)
        p_winner = model.predict_proba(x_test)[:, class_one_index]
        predictions_by_model[model_name] = (predictions, p_winner)
        metrics = classification_metrics(y_test, predictions, p_winner)
        fold_results.append(
            {
                "heldout_hackathon": heldout_event,
                "model": model_name,
                "n_train": len(train),
                "n_test": len(test),
                "test_winners": int(y_test.sum()),
                "test_non_winners": int(len(y_test) - y_test.sum()),
                "winner_share": float(y_test.mean()),
                "training_winner_share": float(y_train.mean()),
                "train_technology_vocabulary": len(encoder.classes_),
                "test_projects_with_unseen_technology": int(sum(count > 0 for count in unseen_counts)),
                "unseen_test_tag_entries": int(sum(unseen_counts)),
                "threshold": 0.5,
                **metrics,
            }
        )
        for index, (actual, predicted, probability) in enumerate(
            zip(y_test, predictions, p_winner, strict=True)
        ):
            prediction_rows.append(
                {
                    "project_id": str(test.loc[index, "project_id"]),
                    "heldout_hackathon": heldout_event,
                    "model": model_name,
                    "actual_is_winner": int(actual),
                    "predicted_is_winner": int(predicted),
                    "p_winner": float(probability),
                    "unseen_technology_tags": int(unseen_counts[index]),
                }
            )
            if actual != predicted:
                error_rows.append(
                    {
                        "project_id": str(test.loc[index, "project_id"]),
                        "heldout_hackathon": heldout_event,
                        "model": model_name,
                        "error_type": "false_negative" if actual == 1 else "false_positive",
                        "actual_is_winner": int(actual),
                        "predicted_is_winner": int(predicted),
                        "p_winner": float(probability),
                        "technology_count": int(test.loc[index, "technology_count"]),
                        "unseen_technology_tags": int(unseen_counts[index]),
                    }
                )

    logistic = models["logistic_regression"]
    names = list(encoder.classes_) + ["technology_count_standardized"]
    values = logistic.coef_.ravel()
    train_tag_counts = Counter(tag for tags in train["technology_tags"] for tag in tags)
    for feature, coefficient in zip(names, values, strict=True):
        coefficient_rows.append(
            {
                "heldout_hackathon": heldout_event,
                "feature": feature,
                "feature_type": "technology_indicator"
                if feature != "technology_count_standardized"
                else "numeric_count",
                "coefficient": float(coefficient),
                "train_project_support": train_tag_counts.get(feature, ""),
                "training_projects": len(train),
                "training_vocabulary_size": len(encoder.classes_),
            }
        )

    # Защита от случайного сравнения моделей на разных тестовых строках.
    if len(predictions_by_model) != 2 or any(
        len(pair[0]) != len(test) for pair in predictions_by_model.values()
    ):
        raise RuntimeError("Модели оценены на разных тестовых проектах")
    return fold_results


def configure_outputs(output_dir: Path) -> None:
    """Перенаправляет выходные файлы в другой каталог; пути входных данных сохраняются."""
    global RESULTS_CSV, COEFFICIENTS_CSV, TAG_SUMMARY_CSV, TAG_SCREEN_CSV, ERRORS_CSV
    baseline = output_dir / "results" / "baseline"
    RESULTS_CSV = baseline / RESULTS_CSV.name
    COEFFICIENTS_CSV = baseline / COEFFICIENTS_CSV.name
    TAG_SUMMARY_CSV = baseline / TAG_SUMMARY_CSV.name
    TAG_SCREEN_CSV = baseline / TAG_SCREEN_CSV.name
    ERRORS_CSV = output_dir / "data" / "processed" / ERRORS_CSV.name


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output-dir", type=Path, help="сохранить CSV результатов и ошибок в указанный каталог"
    )
    args = parser.parse_args()
    if args.output_dir is not None:
        configure_outputs(args.output_dir.resolve())
    data, source_info = load_data()
    tag_summary, tag_screen, tag_stats = summarize_tags(data)
    write_csv(
        TAG_SUMMARY_CSV,
        tag_summary,
        [
            "technology",
            "projects",
            "winner_projects",
            "non_winner_projects",
            "winner_prevalence",
            "non_winner_prevalence",
        ],
    )
    write_csv(
        TAG_SCREEN_CSV,
        tag_screen,
        ["suspicious_tag", "projects", "winner_projects", "non_winner_projects", "excluded_from_features"],
    )

    events = sorted(data["hackathon"].astype(str).unique())
    if len(events) != 8:
        raise RuntimeError(f"Ожидалось восемь размеченных хакатонов, получено {len(events)}")
    coefficient_rows: list[dict] = []
    error_rows: list[dict] = []
    prediction_rows: list[dict] = []
    warning_rows: list[dict] = []
    result_rows = []
    for event in events:
        result_rows.extend(
            fit_one_fold(data, event, coefficient_rows, error_rows, prediction_rows, warning_rows)
        )

    results = pd.DataFrame(result_rows)
    if len(results) != 16:
        raise RuntimeError(
            f"Ожидалось 16 строк результатов для восьми событий и двух моделей, получено {len(results)}"
        )
    predictions = pd.DataFrame(prediction_rows)
    prediction_counts = predictions.groupby("project_id")["model"].nunique()
    expected_models = {"dummy_prior", "logistic_regression"}
    if (
        len(predictions) != 2 * EXPECTED_ROWS
        or len(prediction_counts) != EXPECTED_ROWS
        or not prediction_counts.eq(2).all()
        or set(predictions["model"]) != expected_models
        or predictions.duplicated(["project_id", "model"]).any()
    ):
        raise RuntimeError("Для каждой пары «проект, модель» нужен ровно один тестовый прогноз")
    errors = pd.DataFrame(
        error_rows,
        columns=[
            "project_id",
            "heldout_hackathon",
            "model",
            "error_type",
            "actual_is_winner",
            "predicted_is_winner",
            "p_winner",
            "technology_count",
            "unseen_technology_tags",
        ],
    )
    write_csv(
        RESULTS_CSV,
        result_rows,
        [
            "heldout_hackathon",
            "model",
            "n_train",
            "n_test",
            "test_winners",
            "test_non_winners",
            "winner_share",
            "training_winner_share",
            "train_technology_vocabulary",
            "test_projects_with_unseen_technology",
            "unseen_test_tag_entries",
            "threshold",
            "precision",
            "recall",
            "f1",
            "average_precision",
            "true_positive",
            "false_positive",
            "true_negative",
            "false_negative",
        ],
    )
    write_csv(
        COEFFICIENTS_CSV,
        coefficient_rows,
        [
            "heldout_hackathon",
            "feature",
            "feature_type",
            "coefficient",
            "train_project_support",
            "training_projects",
            "training_vocabulary_size",
        ],
    )
    write_csv(
        ERRORS_CSV,
        errors.to_dict(orient="records"),
        [
            "project_id",
            "heldout_hackathon",
            "model",
            "error_type",
            "actual_is_winner",
            "predicted_is_winner",
            "p_winner",
            "technology_count",
            "unseen_technology_tags",
        ],
    )
    # Macro даёт каждому событию одинаковый вес; pooled считает по всем проектам.
    metric_columns = ["precision", "recall", "f1", "average_precision"]
    macro_metrics = results.groupby("model")[metric_columns].mean().to_dict(orient="index")
    pooled_metrics = {}
    for model_name in ("dummy_prior", "logistic_regression"):
        model_predictions = predictions.loc[predictions["model"] == model_name]
        pooled_metrics[model_name] = classification_metrics(
            model_predictions["actual_is_winner"].to_numpy(dtype="int8"),
            model_predictions["predicted_is_winner"].to_numpy(dtype="int8"),
            model_predictions["p_winner"].to_numpy(dtype=float),
        )
    print(
        json.dumps(
            {
                "revision": REVISION,
                "source_rows": source_info["source_rows"],
                "projects": len(data),
                "winners": int(data["is_winner"].sum()),
                "non_winners": int(len(data) - data["is_winner"].sum()),
                "events": events,
                "unique_clean_technologies": tag_stats["unique_technology_tags"],
                "outcome_like_tags": tag_stats["outcome_like_tag_summary"],
                "logistic_f1_better_folds": int(
                    (
                        results.pivot(index="heldout_hackathon", columns="model", values="f1")[
                            "logistic_regression"
                        ]
                        > results.pivot(index="heldout_hackathon", columns="model", values="f1")[
                            "dummy_prior"
                        ]
                    ).sum()
                ),
                "logistic_ap_better_folds": int(
                    (
                        results.pivot(index="heldout_hackathon", columns="model", values="average_precision")[
                            "logistic_regression"
                        ]
                        > results.pivot(
                            index="heldout_hackathon", columns="model", values="average_precision"
                        )["dummy_prior"]
                    ).sum()
                ),
                "error_rows": len(errors),
                "coefficient_rows": len(coefficient_rows),
                "warnings": warning_rows,
                "versions": {
                    "numpy": np.__version__,
                    "pandas": pd.__version__,
                    "scikit-learn": sklearn.__version__,
                },
                "macro_metrics": macro_metrics,
                "pooled_metrics": pooled_metrics,
                "results": str(RESULTS_CSV),
            },
            ensure_ascii=False,
            indent=2,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
