"""Интерфейс собственной модели. Вычислительные методы реализует автор."""
from __future__ import annotations

import numpy as np


def linear_score(X: np.ndarray, weights: np.ndarray, bias: float) -> np.ndarray:
    """Принимает X (N, D), weights (D,), bias; возвращает линейные оценки (N,)."""
    raise NotImplementedError("Линейное преобразование пока не реализовано")


def sigmoid(logits: np.ndarray) -> np.ndarray:
    """Возвращает вероятности той же формы, устойчиво в том числе при logits ±1000."""
    raise NotImplementedError("Устойчивая сигмоида пока не реализована")


def binary_cross_entropy(y: np.ndarray, logits: np.ndarray) -> float:
    """Возвращает среднюю BCE из меток 0/1 и logits формы (N,), без регуляризации."""
    raise NotImplementedError("Binary Cross-Entropy пока не реализована")


def loss_and_gradients(
    X: np.ndarray, y: np.ndarray, weights: np.ndarray, bias: float, l2: float = 0.0,
) -> tuple[float, np.ndarray, float]:
    """Возвращает loss, градиент весов (D,) и градиент смещения."""
    # Договорённость: mean(BCE) + l2/2 * ||weights||²; bias не штрафуется.
    raise NotImplementedError("Функция потерь и её градиенты пока не реализованы")


class NumpyLogisticRegression:
    """Бинарный классификатор с будущим интерфейсом fit/predict_proba/predict."""

    # Эти атрибуты должен создавать fit, после фактического обучения.
    coef_: np.ndarray       # (1, D), как у бинарной LogisticRegression sklearn.
    intercept_: np.ndarray  # (1,).
    classes_: np.ndarray    # (2,), порядок классов [0, 1].
    loss_history_: list[float]
    n_iter_: int

    def __init__(
        self, learning_rate: float = 0.1, max_iter: int = 1000,
        l2: float = 0.0, tol: float = 1e-8,
    ) -> None:
        """Задаёт шаг, предел итераций, L2 и допуск изменения loss между шагами."""
        self.learning_rate = learning_rate
        self.max_iter = max_iter
        self.l2 = l2
        self.tol = tol

    def fit(self, X: np.ndarray, y: np.ndarray) -> NumpyLogisticRegression:
        """Обучается на X (N, D), y (N,) со значениями 0/1 и возвращает self."""
        # Автор реализует инициализацию, градиентный спуск и критерий остановки.
        raise NotImplementedError("Обучение пока не реализовано")

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        """Возвращает (N, 2): вероятности классов 0 и 1; сумма каждой строки равна 1."""
        raise NotImplementedError("Предсказание вероятностей пока не реализовано")

    def predict(self, X: np.ndarray) -> np.ndarray:
        """Возвращает метки (N,): класс 1 при p > 0.5; при равенстве — класс 0."""
        raise NotImplementedError("Предсказание классов пока не реализовано")
