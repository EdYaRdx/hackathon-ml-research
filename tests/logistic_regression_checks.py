"""Отдельные проверки будущей модели; сейчас ожидается NotImplementedError.

Запуск: python -m pytest tests/logistic_regression_checks.py -q
Одна проверка: добавьте -k sigmoid (или часть другого имени).
Имя файла намеренно не входит в стандартный поиск pytest.
"""
import numpy as np
import pytest
from sklearn.linear_model import LogisticRegression

from hackathon_ml.logistic_regression import (
    NumpyLogisticRegression, binary_cross_entropy, linear_score,
    loss_and_gradients, sigmoid,
)


def small_data():
    """Фиксированный синтетический пример, не строки исходного датасета."""
    X = np.array([[-2., -1.], [-1., 0.], [-0.5, 1.], [0., -1.],
                  [0.5, 0.], [1., 1.], [1.5, -0.5], [2., 1.]])
    y = np.array([0, 0, 1, 0, 1, 1, 0, 1])
    return X, y


def test_linear_score_shape_and_values():
    X = np.array([[1., 2.], [3., 4.], [-1., 0.]])
    actual = linear_score(X, np.array([2., -1.]), 0.5)
    assert actual.shape == (3,)
    np.testing.assert_allclose(actual, [0.5, 2.5, -1.5])


def test_sigmoid_is_stable():
    with np.errstate(over="raise", invalid="raise"):
        probabilities = sigmoid(np.array([-1000., -1., 0., 1., 1000.]))
    assert probabilities.shape == (5,)
    assert np.isfinite(probabilities).all()
    np.testing.assert_allclose(probabilities[[0, 2, 4]], [0., 0.5, 1.])
    assert np.all(np.diff(probabilities) >= 0)
    assert np.all((0 <= probabilities) & (probabilities <= 1))


def test_bce_values_and_extreme_logits():
    y = np.array([0, 1])
    assert binary_cross_entropy(y, np.zeros(2)) == pytest.approx(np.log(2))
    with np.errstate(over="raise", invalid="raise"):
        correct = binary_cross_entropy(y, np.array([-1000., 1000.]))
        incorrect = binary_cross_entropy(y, np.array([1000., -1000.]))
    assert correct == pytest.approx(0., abs=1e-12)
    assert incorrect == pytest.approx(1000.)


def test_gradients_by_finite_differences():
    X, y = small_data()
    weights, bias, l2 = np.array([0.3, -0.2]), 0.1, 0.2
    _, gradient, bias_gradient = loss_and_gradients(X, y, weights, bias, l2)
    assert gradient.shape == weights.shape
    epsilon = 1e-6
    numerical = np.empty_like(weights)
    for j in range(len(weights)):
        step = np.zeros_like(weights)
        step[j] = epsilon
        upper = loss_and_gradients(X, y, weights + step, bias, l2)[0]
        lower = loss_and_gradients(X, y, weights - step, bias, l2)[0]
        numerical[j] = (upper - lower) / (2 * epsilon)
    upper = loss_and_gradients(X, y, weights, bias + epsilon, l2)[0]
    lower = loss_and_gradients(X, y, weights, bias - epsilon, l2)[0]
    np.testing.assert_allclose(gradient, numerical, atol=1e-7, rtol=1e-5)
    assert bias_gradient == pytest.approx((upper - lower) / (2 * epsilon), abs=1e-7, rel=1e-5)


def test_l2_matches_loss_and_gradient_contract():
    X, y = small_data()
    weights, bias, l2 = np.array([0.3, -0.2]), 0.4, 0.2
    base_loss, base_gradient, base_bias = loss_and_gradients(X, y, weights, bias, 0.)
    loss, gradient, bias_gradient = loss_and_gradients(X, y, weights, bias, l2)
    assert loss - base_loss == pytest.approx(l2 / 2 * np.dot(weights, weights))
    np.testing.assert_allclose(gradient - base_gradient, l2 * weights)
    assert bias_gradient == pytest.approx(base_bias)


def test_small_gradient_step_decreases_loss():
    X, y = small_data()
    weights, bias, l2 = np.zeros(X.shape[1]), 0., 0.2
    loss, gradient, bias_gradient = loss_and_gradients(X, y, weights, bias, l2)
    updated = loss_and_gradients(X, y, weights - 0.05 * gradient, bias - 0.05 * bias_gradient, l2)[0]
    assert updated < loss


def test_prediction_shapes_and_probability_contract():
    X, y = small_data()
    model = NumpyLogisticRegression(l2=0.2)
    assert model.fit(X, y) is model
    probabilities = model.predict_proba(X)
    predictions = model.predict(X)
    assert probabilities.shape == (len(y), 2)
    assert predictions.shape == (len(y),)
    assert model.coef_.shape == (1, X.shape[1])
    assert model.intercept_.shape == (1,)
    np.testing.assert_array_equal(model.classes_, [0, 1])
    assert np.isfinite(probabilities).all()
    assert np.all((0 <= probabilities) & (probabilities <= 1))
    np.testing.assert_allclose(probabilities.sum(axis=1), 1.)
    np.testing.assert_array_equal(predictions, (probabilities[:, 1] > 0.5).astype(int))


def test_matches_sklearn_on_fixed_data():
    X, y = small_data()
    l2 = 0.2
    # У lbfgs в закреплённом sklearn штраф к средней loss равен 1/(C*N).
    reference = LogisticRegression(C=1 / (len(y) * l2), solver="lbfgs", max_iter=5000, tol=1e-10)
    reference.fit(X, y)
    model = NumpyLogisticRegression(learning_rate=0.1, max_iter=20000, l2=l2, tol=1e-10)
    model.fit(X, y)
    np.testing.assert_allclose(model.predict_proba(X), reference.predict_proba(X), atol=2e-3, rtol=0)
    own_loss = loss_and_gradients(X, y, model.coef_[0], float(model.intercept_[0]), l2)[0]
    reference_loss = loss_and_gradients(X, y, reference.coef_[0], float(reference.intercept_[0]), l2)[0]
    assert own_loss == pytest.approx(reference_loss, abs=1e-5)
