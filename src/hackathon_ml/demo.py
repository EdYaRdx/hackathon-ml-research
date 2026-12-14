"""Маленький офлайн-пример существующего табличного конвейера на синтетике."""

import numpy as np
import pandas as pd

from hackathon_ml.evaluation.metrics import classification_metrics
from hackathon_ml.evaluation.splits import split_event
from hackathon_ml.features.technology import encode_technology_fold, normalize_and_screen_tags
from hackathon_ml.logistic_regression import NumpyLogisticRegression


def run_demo() -> dict:
    """Показывает train-only подготовку и LOHO без данных Devpost и файловых записей."""
    rows = []
    for event in ("пример-A", "пример-B", "пример-C"):
        for number, tags in enumerate(
            (["javascript"], ["python", "numpy"], ["javascript"], ["numpy", "python"])
        ):
            clean, _, _, _ = normalize_and_screen_tags(tags)
            rows.append(
                {
                    "project_id": f"{event}-{number}",
                    "hackathon": event,
                    "is_winner": number % 2,
                    "technology_tags": clean,
                    "technology_count": len(clean),
                }
            )
    data = pd.DataFrame(rows)
    folds = []
    for event in sorted(data.hackathon.unique()):
        train, test = split_event(data, event)
        x_train, x_test, _, _ = encode_technology_fold(train, test)
        # Настройки относятся только к демонстрации, исследовательские протоколы не меняются.
        model = NumpyLogisticRegression(learning_rate=0.2, max_iter=2000, l2=0.05, tol=1e-10)
        model.fit(x_train, train.is_winner.to_numpy())
        scores = model.predict_proba(x_test)[:, 1]
        metrics = classification_metrics(test.is_winner.to_numpy(), model.predict(x_test), scores)
        folds.append(
            {
                "event": event,
                "train_projects": len(train),
                "test_projects": len(test),
                "average_precision": float(metrics["average_precision"]),
                "f1": float(metrics["f1"]),
                "iterations": int(model.n_iter_),
                "stop_reason": model.stop_reason_,
            }
        )
    return {
        "data": "Синтетический пример, не результат исследования Devpost",
        "projects": len(data),
        "macro_test_ap": float(np.mean([fold["average_precision"] for fold in folds])),
        "folds": folds,
    }
