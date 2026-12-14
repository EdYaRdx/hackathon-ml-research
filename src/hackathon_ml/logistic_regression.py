"""Бинарная логистическая регрессия с пакетным градиентным спуском."""

from __future__ import annotations

from numbers import Integral, Real

import numpy as np


def linear_score(X: np.ndarray, weights: np.ndarray, bias: float) -> np.ndarray:
    """Вычисляет X @ weights + bias и возвращает N логитов."""
    X, weights = np.asarray(X, dtype=float), np.asarray(weights, dtype=float)
    if X.ndim != 2 or weights.ndim != 1 or X.shape[1] != len(weights) or np.ndim(bias) != 0:
        raise ValueError("Нужны X (N, D), weights (D,) и скалярный bias")
    return X @ weights + bias


def sigmoid(logits: np.ndarray) -> np.ndarray:
    """Преобразует логиты в вероятности, сохраняя форму входного массива."""
    logits = np.asarray(logits, dtype=float)
    probabilities = np.empty_like(logits)
    positive = logits >= 0
    # Аргумент exp в обеих ветвях неположителен, поэтому экспонента не переполняется.
    probabilities[positive] = 1 / (1 + np.exp(-logits[positive]))
    exp_logits = np.exp(logits[~positive])
    probabilities[~positive] = exp_logits / (1 + exp_logits)
    return probabilities


def binary_cross_entropy(y: np.ndarray, logits: np.ndarray) -> float:
    """Вычисляет среднюю бинарную кросс-энтропию по меткам 0/1 и логитам формы (N,)."""
    y = np.asarray(y, dtype=float)
    logits = np.asarray(logits, dtype=float)
    if y.ndim != 1 or logits.shape != y.shape or y.size == 0:
        raise ValueError("y и logits должны быть непустыми векторами одинаковой формы")
    # logaddexp вычисляет log(1 + exp(z)) без явной большой экспоненты.
    return float(np.mean(np.logaddexp(0, logits) - y * logits))


def loss_and_gradients(
    X: np.ndarray,
    y: np.ndarray,
    weights: np.ndarray,
    bias: float,
    l2: float = 0.0,
) -> tuple[float, np.ndarray, float]:
    """Возвращает значение функции потерь с L2, градиент весов и производную по смещению."""
    X = np.asarray(X, dtype=float)
    y = np.asarray(y, dtype=float)
    weights = np.asarray(weights, dtype=float)
    logits = linear_score(X, weights, bias)
    loss = binary_cross_entropy(y, logits) + l2 / 2 * np.dot(weights, weights)
    residual = sigmoid(logits) - y
    # p − y — производная потерь по логитам. L2 добавляется только к градиенту весов.
    gradient = X.T @ residual / len(y) + l2 * weights
    bias_gradient = float(np.mean(residual))
    return float(loss), gradient, bias_gradient


def _feature_matrix(X: np.ndarray) -> np.ndarray:
    """Преобразует признаки в непустую матрицу конечных чисел."""
    try:
        X = np.asarray(X, dtype=float)
    except (TypeError, ValueError) as error:
        raise ValueError("X должна быть числовой матрицей") from error
    if X.ndim != 2 or 0 in X.shape or not np.isfinite(X).all():
        raise ValueError("X должна иметь форму (N, D), N и D > 0, без NaN и inf")
    return X


class NumpyLogisticRegression:
    """Бинарный классификатор с фиксированным шагом пакетного градиентного спуска."""

    coef_: np.ndarray  # (1, D), как у бинарной LogisticRegression sklearn.
    intercept_: np.ndarray  # (1,).
    classes_: np.ndarray  # (2,), порядок классов [0, 1].
    loss_history_: list[float]
    n_iter_: int
    stop_reason_: str
    converged_: bool

    def __init__(
        self,
        learning_rate: float = 0.1,
        max_iter: int = 1000,
        l2: float = 0.0,
        tol: float = 1e-8,
    ) -> None:
        """Задаёт шаг, предел итераций, силу L2 и допуск изменения функции потерь."""
        self.learning_rate = learning_rate
        self.max_iter = max_iter
        self.l2 = l2
        self.tol = tol

    def fit(self, X: np.ndarray, y: np.ndarray) -> NumpyLogisticRegression:
        """Обучает модель на матрице X и векторе бинарных меток y, возвращает self."""
        for name, value in [("learning_rate", self.learning_rate), ("l2", self.l2), ("tol", self.tol)]:
            if (
                not isinstance(value, Real)
                or isinstance(value, (bool, np.bool_))
                or not np.isfinite(value)
                or value < 0
            ):
                raise ValueError(f"{name} должен быть конечным неотрицательным числом")
        if self.learning_rate == 0:
            raise ValueError("learning_rate должен быть больше нуля")
        if (
            not isinstance(self.max_iter, Integral)
            or isinstance(self.max_iter, (bool, np.bool_))
            or self.max_iter < 1
        ):
            raise ValueError("max_iter должен быть положительным целым числом")
        X = _feature_matrix(X)
        try:
            y = np.asarray(y, dtype=float)
        except (TypeError, ValueError) as error:
            raise ValueError("y должен быть числовым вектором меток 0/1") from error
        if y.ndim != 1 or len(y) != len(X) or not np.isin(y, [0, 1]).all():
            raise ValueError("y должен иметь форму (N,) и содержать только метки 0/1")
        if np.unique(y).size != 2:
            raise ValueError("Для обучения нужны оба класса: 0 и 1")

        # Каждый fit начинает с нулевых весов. История включает начальное значение потерь.
        weights, bias = np.zeros(X.shape[1]), 0.0
        with np.errstate(over="ignore", invalid="ignore"):
            loss, gradient, bias_gradient = loss_and_gradients(X, y, weights, bias, self.l2)
        if not np.isfinite(loss) or not np.isfinite(gradient).all() or not np.isfinite(bias_gradient):
            raise ValueError("Начальные loss или градиенты не конечны; проверьте масштаб X")
        history = [loss]
        stop_reason = "max_iter"
        # Один шаг требует O(ND) операций для N объектов и D признаков.
        for iteration in range(1, self.max_iter + 1):
            with np.errstate(over="ignore", invalid="ignore"):
                weights -= self.learning_rate * gradient
                bias -= self.learning_rate * bias_gradient
                new_loss, gradient, bias_gradient = loss_and_gradients(X, y, weights, bias, self.l2)
            if not np.isfinite(new_loss) or not np.isfinite(gradient).all() or not np.isfinite(bias_gradient):
                raise ValueError("Обучение стало численно неустойчивым; проверьте масштаб X и learning_rate")
            history.append(new_loss)
            # Малое изменение потерь может означать медленный ход оптимизации.
            if abs(new_loss - loss) <= self.tol:
                stop_reason = "loss_change"
                break
            loss = new_loss

        self.coef_ = weights.reshape(1, -1)
        self.intercept_ = np.array([bias])
        self.classes_ = np.array([0, 1])
        self.loss_history_ = history
        self.n_iter_ = iteration
        self.stop_reason_ = stop_reason
        self.converged_ = stop_reason == "loss_change"
        return self

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        """Возвращает (N, 2): вероятности классов 0 и 1; сумма каждой строки равна 1."""
        if not hasattr(self, "coef_"):
            raise ValueError("Модель не обучена: сначала вызовите fit")
        X = _feature_matrix(X)
        if X.shape[1] != self.coef_.shape[1]:
            raise ValueError("Количество признаков X не совпадает с обучающей матрицей")
        probabilities = sigmoid(linear_score(X, self.coef_[0], float(self.intercept_[0])))
        return np.column_stack((1 - probabilities, probabilities))

    def predict(self, X: np.ndarray) -> np.ndarray:
        """Возвращает метки (N,): класс 1 при p > 0.5; при равенстве — класс 0."""
        return (self.predict_proba(X)[:, 1] > 0.5).astype(int)
