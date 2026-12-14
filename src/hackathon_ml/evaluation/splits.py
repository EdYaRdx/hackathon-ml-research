"""Разделение выборки с удержанием одного хакатона целиком."""

from __future__ import annotations

import pandas as pd


def split_event(data: pd.DataFrame, heldout_event: str) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Возвращает обучающую и тестовую части. В каждой должны быть оба класса."""
    # Хакатон целиком попадает в тест. Индексы таблиц обновляются для последующего обращения через loc.
    train = data.loc[data["hackathon"] != heldout_event].reset_index(drop=True)
    test = data.loc[data["hackathon"] == heldout_event].reset_index(drop=True)
    if len(test) == 0 or set(test["is_winner"].unique()) != {0, 1}:
        raise RuntimeError(f"Held-out event {heldout_event!r} must contain both classes")
    if set(train["is_winner"].unique()) != {0, 1}:
        raise RuntimeError(f"Training data without {heldout_event!r} must contain both classes")
    return train, test
