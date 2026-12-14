"""Две независимые реализации AP для сверки с основным расчётом sklearn."""

import numpy as np
import pandas as pd


def ranking_ap(y: np.ndarray, p: np.ndarray) -> float:
    """Независимо вычисляет AP, объединяя проекты с одинаковой оценкой."""
    order = np.argsort(-p, kind="stable")
    ranked = p[order]
    ends = np.flatnonzero(np.r_[ranked[1:] != ranked[:-1], True])
    tp = np.cumsum(y[order])[ends]
    return float(np.sum(np.diff(np.r_[0, tp]) * (tp / (ends + 1))) / tp[-1])


def grouped_average_precision(group: pd.DataFrame) -> float:
    """Сверяет AP через группы равных оценок; ожидает хотя бы одного победителя."""
    # AP в точках смены порога, с объединением всех совпавших оценок.
    ranks = group.groupby("score", sort=True).label.agg(["sum", "size"]).iloc[::-1]
    precision = ranks["sum"].cumsum() / ranks["size"].cumsum()
    return float((precision * ranks["sum"]).sum() / ranks["sum"].sum())
