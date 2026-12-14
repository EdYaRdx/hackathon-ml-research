"""Сравнение пакетного градиентного спуска NumPy и L-BFGS на восьми LOHO-разбиениях."""

from __future__ import annotations

import argparse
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
from hackathon_ml.features.technology import encode_technology_fold
from hackathon_ml.logistic_regression import NumpyLogisticRegression, loss_and_gradients

ROOT = Path(__file__).resolve().parents[1]
# Шаг проверен по обучающей части. Число итераций ограничено до тестовой оценки.
C = 1.0
LEARNING_RATE = 1.0
NUMPY_MAX_ITER = 5000
NUMPY_TOL = 1e-8
SKLEARN_MAX_ITER = 1000
SKLEARN_TOL = 1e-8


def run_comparison(output_dir: Path) -> pd.DataFrame:
    """Сохраняет агрегаты сравнения и историю функции потерь."""
    data, _ = load_data(
        ROOT / f"data/raw/devpost-hacks-{REVISION}.jsonl", ROOT / "data/processed/analytical_projects.csv"
    )
    events = sorted(data.hackathon.unique())
    if len(events) != 8:
        raise RuntimeError("Ожидались прежние восемь хакатонов")
    result_rows, history_rows, difference_rows = [], [], []
    # Число потоков одинаково для сопоставления времени обучения.
    with threadpool_limits(limits=1):
        for event in events:
            train, test = split_event(data, event)
            X_train, X_test, encoder, _ = encode_technology_fold(train, test)
            y_train = train.is_winner.to_numpy(dtype="int8")
            y_test = test.is_winner.to_numpy(dtype="int8")
            # Для средней BCE коэффициент L2 равен 1/(C*N_train), как в закреплённом sklearn.
            l2 = 1 / (C * len(train))
            models = {
                "sklearn_lbfgs": LogisticRegression(
                    C=C, solver="lbfgs", max_iter=SKLEARN_MAX_ITER, tol=SKLEARN_TOL, random_state=0
                ),
                "numpy_gd": NumpyLogisticRegression(
                    learning_rate=LEARNING_RATE, max_iter=NUMPY_MAX_ITER, l2=l2, tol=NUMPY_TOL
                ),
            }
            scores = {}
            for name, model in models.items():
                with warnings.catch_warnings(record=True) as caught:
                    warnings.simplefilter("always")
                    started = perf_counter()
                    model.fit(X_train, y_train)
                    fit_seconds = perf_counter() - started
                convergence_warnings = sum(issubclass(w.category, ConvergenceWarning) for w in caught)
                train_scores = model.predict_proba(X_train)[:, list(model.classes_).index(1)]
                test_scores = model.predict_proba(X_test)[:, list(model.classes_).index(1)]
                scores[name] = {"train": train_scores, "test": test_scores}
                objective, gradient, bias_gradient = loss_and_gradients(
                    X_train, y_train, model.coef_[0], float(model.intercept_[0]), l2
                )
                numpy_model = name == "numpy_gd"
                history = np.asarray(model.loss_history_) if numpy_model else np.array([])
                result_rows.append(
                    {
                        "heldout_hackathon": event,
                        "model": name,
                        "n_train": len(train),
                        "n_test": len(test),
                        "test_winners": int(y_test.sum()),
                        "n_features": X_train.shape[1],
                        "train_tag_vocabulary": len(encoder.classes_),
                        "C": C,
                        "l2": l2,
                        "threshold": 0.5,
                        "learning_rate": LEARNING_RATE if numpy_model else np.nan,
                        "max_iter": NUMPY_MAX_ITER if numpy_model else SKLEARN_MAX_ITER,
                        "tol": NUMPY_TOL if numpy_model else SKLEARN_TOL,
                        "n_iter": int(model.n_iter_ if numpy_model else model.n_iter_[0]),
                        "stop_reason": model.stop_reason_
                        if numpy_model
                        else ("solver_limit" if convergence_warnings else "solver_converged"),
                        "converged": model.converged_ if numpy_model else convergence_warnings == 0,
                        "last_loss_change": abs(history[-1] - history[-2]) if numpy_model else np.nan,
                        "loss_increases": int((np.diff(history) > 0).sum()) if numpy_model else np.nan,
                        "gradient_norm": float(np.sqrt(np.dot(gradient, gradient) + bias_gradient**2)),
                        "train_objective": objective,
                        "fit_seconds": fit_seconds,
                        "train_ap": average_precision_score(y_train, train_scores),
                        **classification_metrics(y_test, (test_scores > 0.5).astype(int), test_scores),
                        "numpy_version": np.__version__,
                        "sklearn_version": sklearn.__version__,
                        "dataset_revision": REVISION,
                        "blas_threads": 1,
                    }
                )
                if numpy_model:
                    history_rows.extend(
                        {"heldout_hackathon": event, "iteration": i, "objective": value}
                        for i, value in enumerate(history)
                    )
            # Вероятности сравниваются попарно для одних и тех же проектов.
            for split, expected_length in [("train", len(train)), ("test", len(test))]:
                reference, own = scores["sklearn_lbfgs"][split], scores["numpy_gd"][split]
                if len(reference) != expected_length or len(own) != expected_length:
                    raise RuntimeError("Нарушено соответствие строк при сравнении вероятностей")
                difference = own - reference
                difference_rows.append(
                    {
                        "heldout_hackathon": event,
                        "split": split,
                        "n_objects": expected_length,
                        "mean_abs_difference": float(np.abs(difference).mean()),
                        "max_abs_difference": float(np.abs(difference).max()),
                        "rms_difference": float(np.sqrt(np.mean(difference**2))),
                        "decision_disagreements": int(((own > 0.5) != (reference > 0.5)).sum()),
                    }
                )
            own_row = result_rows[-1]
            print(
                f"{event}: NumPy {own_row['n_iter']} шагов, {own_row['stop_reason']}, "
                f"loss={own_row['train_objective']:.8f}, {own_row['fit_seconds']:.2f} с",
                flush=True,
            )

    results = pd.DataFrame(result_rows)
    summaries = []
    for name, group in results.groupby("model", sort=False):
        tp, fp, fn = group.true_positive.sum(), group.false_positive.sum(), group.false_negative.sum()
        summaries.append(
            {
                "model": name,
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
                "total_iterations": group.n_iter.sum(),
                "converged_folds": int(group.converged.sum()),
            }
        )
    summary = pd.DataFrame(summaries)
    output_dir.mkdir(parents=True, exist_ok=True)
    for name, frame in [
        ("comparison_results.csv", results),
        ("loss_history.csv", pd.DataFrame(history_rows)),
        ("probability_comparison.csv", pd.DataFrame(difference_rows)),
        ("summary.csv", summary),
    ]:
        frame.to_csv(output_dir / name, index=False)
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=ROOT / "results/logistic_regression",
        help="каталог для четырёх CSV сравнения, без изменения исторического baseline",
    )
    args = parser.parse_args()
    summary = run_comparison(args.output_dir.resolve())
    print(summary.to_string(index=False), flush=True)


if __name__ == "__main__":
    main()
