"""Технологии, метаданные и их объединение на прежних восьми LOHO-разбиениях."""

from __future__ import annotations

import argparse
import hashlib
import warnings
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd
import sklearn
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
# Используется допуск L-BFGS из сравнения оптимизаторов.
C, SKLEARN_MAX_ITER, SKLEARN_TOL = 1.0, 1000, 1e-8
# Шаг NumPy зафиксирован до оценки на тесте.
NUMPY_LEARNING_RATE, NUMPY_MAX_ITER, NUMPY_TOL = 0.1, 5000, 1e-8


def run_comparison(output_dir: Path, numpy_check: bool = False) -> pd.DataFrame:
    """Сравнивает заранее заданные представления и сохраняет агрегированные метрики."""
    data, _ = load_data(
        ROOT / f"data/raw/devpost-hacks-{REVISION}.jsonl", ROOT / "data/processed/analytical_projects.csv"
    )
    results, histories, correlations, scaling, probability_differences = [], [], [], [], []
    with threadpool_limits(limits=1):
        for event in sorted(data.hackathon.unique()):
            train, test = split_event(data, event)
            x_train_tech, x_test_tech, _, _ = encode_technology_fold(train, test)
            x_train_meta, x_test_meta, scaler = encode_metadata_fold(train, test)
            y_train, y_test = train.is_winner.to_numpy(), test.is_winner.to_numpy()
            l2 = 1 / (C * len(train))
            # Корреляции описывают обучающие данные. Набор признаков задан заранее.
            corr = np.corrcoef(x_train_meta, rowvar=False)
            matrix_rank = int(np.linalg.matrix_rank(x_train_meta))
            for i, first in enumerate(METADATA_FEATURES):
                scaling.append(
                    {
                        "heldout_hackathon": event,
                        "feature": first,
                        "train_mean_after_log": scaler.mean_[i],
                        "train_scale": scaler.scale_[i],
                        "train_unique": train[first].nunique(),
                        "train_matrix_rank": matrix_rank,
                    }
                )
                for j in range(i + 1, len(METADATA_FEATURES)):
                    correlations.append(
                        {
                            "heldout_hackathon": event,
                            "first": first,
                            "second": METADATA_FEATURES[j],
                            "train_correlation": corr[i, j],
                            "same_scaled_column": np.allclose(
                                x_train_meta[:, i], x_train_meta[:, j], atol=1e-12, rtol=0
                            ),
                        }
                    )
            matrices = {
                "technology": (x_train_tech, x_test_tech),
                "metadata": (x_train_meta, x_test_meta),
                "technology_metadata": (
                    np.column_stack((x_train_tech, x_train_meta)),
                    np.column_stack((x_test_tech, x_test_meta)),
                ),
            }
            combined_reference_scores = None
            jobs = [(name, "sklearn_lbfgs") for name in matrices]
            if numpy_check:
                jobs.append(("technology_metadata", "numpy_gd"))
            for feature_set, model_name in jobs:
                x_train, x_test = matrices[feature_set]
                # Верхняя граница L для J равна ||[X,1]||_F²/(4N) + lambda.
                # Она оценивается по обучающей выборке и используется для проверки шага.
                smoothness_bound = (np.square(x_train).sum() / len(train) + 1) / 4 + l2
                own = model_name == "numpy_gd"
                if own and NUMPY_LEARNING_RATE * smoothness_bound > 1:
                    raise ValueError("Фиксированный шаг NumPy превышает безопасную train-only границу")
                model = (
                    NumpyLogisticRegression(
                        learning_rate=NUMPY_LEARNING_RATE, max_iter=NUMPY_MAX_ITER, tol=NUMPY_TOL, l2=l2
                    )
                    if own
                    else LogisticRegression(
                        C=C, solver="lbfgs", max_iter=SKLEARN_MAX_ITER, tol=SKLEARN_TOL, random_state=0
                    )
                )
                with warnings.catch_warnings(record=True) as caught:
                    warnings.simplefilter("always")
                    started = perf_counter()
                    model.fit(x_train, y_train)
                    seconds = perf_counter() - started
                limited = any(issubclass(w.category, ConvergenceWarning) for w in caught)
                train_scores, test_scores = (
                    model.predict_proba(x_train)[:, 1],
                    model.predict_proba(x_test)[:, 1],
                )
                objective, gradient, bias_gradient = loss_and_gradients(
                    x_train, y_train, model.coef_[0], float(model.intercept_[0]), l2
                )
                history = model.loss_history_ if own else []
                results.append(
                    {
                        "heldout_hackathon": event,
                        "features": feature_set,
                        "model": model_name,
                        "n_train": len(train),
                        "n_test": len(test),
                        "test_winners": int(y_test.sum()),
                        "n_features": x_train.shape[1],
                        "C": C,
                        "l2": l2,
                        "threshold": 0.5,
                        "max_iter": NUMPY_MAX_ITER if own else SKLEARN_MAX_ITER,
                        "tol": NUMPY_TOL if own else SKLEARN_TOL,
                        "learning_rate": NUMPY_LEARNING_RATE if own else np.nan,
                        "n_iter": model.n_iter_ if own else int(model.n_iter_[0]),
                        "stop_reason": model.stop_reason_
                        if own
                        else ("solver_limit" if limited else "solver_converged"),
                        "converged": model.converged_ if own else not limited,
                        "last_loss_change": abs(history[-1] - history[-2]) if own else np.nan,
                        "loss_increases": int((np.diff(history) > 0).sum()) if own else np.nan,
                        "gradient_norm": float(np.hypot(np.linalg.norm(gradient), bias_gradient)),
                        "train_objective": objective,
                        "train_ap": average_precision_score(y_train, train_scores),
                        **classification_metrics(y_test, (test_scores > 0.5).astype(int), test_scores),
                        "fit_seconds": seconds,
                        "train_smoothness_bound": smoothness_bound,
                        "train_ids_sha256": hashlib.sha256("\n".join(train.project_id).encode()).hexdigest(),
                        "test_ids_sha256": hashlib.sha256("\n".join(test.project_id).encode()).hexdigest(),
                        "dataset_revision": REVISION,
                        "numpy_version": np.__version__,
                        "sklearn_version": sklearn.__version__,
                        "blas_threads": 1,
                    }
                )
                if own:
                    histories.extend(
                        {"heldout_hackathon": event, "iteration": i, "objective": value}
                        for i, value in enumerate(history)
                    )
                    for split, scores, reference in [
                        ("train", train_scores, combined_reference_scores[0]),
                        ("test", test_scores, combined_reference_scores[1]),
                    ]:
                        difference = np.abs(scores - reference)
                        probability_differences.append(
                            {
                                "heldout_hackathon": event,
                                "split": split,
                                "n_objects": len(scores),
                                "mean_abs_difference": difference.mean(),
                                "max_abs_difference": difference.max(),
                                "decision_disagreements": int(((scores > 0.5) != (reference > 0.5)).sum()),
                            }
                        )
                elif feature_set == "technology_metadata":
                    combined_reference_scores = train_scores, test_scores
            print(f"{event}: проверены {len(jobs)} варианта", flush=True)
    frame = pd.DataFrame(results)
    summaries = []
    for (features, model), group in frame.groupby(["features", "model"], sort=False):
        tp, fp, fn = group.true_positive.sum(), group.false_positive.sum(), group.false_negative.sum()
        summaries.append(
            {
                "features": features,
                "model": model,
                "folds": len(group),
                "macro_train_ap": group.train_ap.mean(),
                "macro_test_ap": group.average_precision.mean(),
                "macro_precision": group.precision.mean(),
                "macro_recall": group.recall.mean(),
                "macro_f1": group.f1.mean(),
                "pooled_precision": tp / (tp + fp) if tp + fp else 0.0,
                "pooled_recall": tp / (tp + fn),
                "pooled_f1": 2 * tp / (2 * tp + fp + fn),
                "total_fit_seconds": group.fit_seconds.sum(),
                "converged_folds": int(group.converged.sum()),
            }
        )
    summary = pd.DataFrame(summaries)
    output_dir.mkdir(parents=True, exist_ok=True)
    outputs = {
        "fold_metrics.csv": frame,
        "summary.csv": summary,
        "train_correlations.csv": pd.DataFrame(correlations),
        "metadata_scaling.csv": pd.DataFrame(scaling),
    }
    if numpy_check:
        outputs.update(
            {
                "numpy_loss_history.csv": pd.DataFrame(histories),
                "numpy_probability_differences.csv": pd.DataFrame(probability_differences),
            }
        )
    for name, table in outputs.items():
        table.to_csv(output_dir / name, index=False)
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=ROOT / "results/metadata_comparison")
    parser.add_argument(
        "--numpy-check",
        action="store_true",
        help="дополнительно восемь обучений NumPy с пределом в 5000 шагов",
    )
    args = parser.parse_args()
    print(run_comparison(args.output_dir.resolve(), args.numpy_check).to_string(index=False), flush=True)


if __name__ == "__main__":
    main()
