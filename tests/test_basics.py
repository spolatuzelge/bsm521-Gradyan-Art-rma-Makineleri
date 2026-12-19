"""Temel dogruluk testleri (pytest gerekmez).

Calistirma (proje kokunden):
    python -m tests.test_basics
"""

import numpy as np

from gbdt import (GradientBoosting, PseudoHuber, RegressionTree,
                  SplitCriteria, SquaredError)

X_HAND = np.array([[1.0], [2.0], [3.0], [4.0]])
Y_HAND = np.array([2.0, 4.0, 10.0, 12.0])


def test_gradient_check():
    """Analitik g ve h, sayisal turevle (merkezi fark) uyusmali."""
    rng = np.random.default_rng(0)
    y, y_pred = rng.normal(size=20), rng.normal(size=20)
    eps = 1e-5
    for loss in [SquaredError(), PseudoHuber(delta=1.5)]:
        num_g = (loss.pointwise(y, y_pred + eps)
                 - loss.pointwise(y, y_pred - eps)) / (2 * eps)
        num_h = (loss.gradient(y, y_pred + eps)
                 - loss.gradient(y, y_pred - eps)) / (2 * eps)
        assert np.allclose(num_g, loss.gradient(y, y_pred), atol=1e-6)
        assert np.allclose(num_h, loss.hessian(y, y_pred), atol=1e-6)


def test_leaf_weight_is_minimum():
    """w* = -G/(H+lambda), yaprak amacinin sayisal minimumuna esit olmali."""
    rng = np.random.default_rng(1)
    g, h = rng.normal(size=10), rng.uniform(0.5, 1.5, size=10)
    reg_lambda = 2.0
    w_star = SplitCriteria(reg_lambda).leaf_weight(g, h)
    w = np.linspace(w_star - 1, w_star + 1, 20001)
    objective = g.sum() * w + 0.5 * (h.sum() + reg_lambda) * w ** 2
    assert abs(w[np.argmin(objective)] - w_star) < 1e-3


def test_hand_example_tree():
    """Elle hesap: agac yapraklari -4 ve +4 olmali."""
    loss = SquaredError()
    y_pred = np.full_like(Y_HAND, loss.initial_prediction(Y_HAND))
    g, h = loss.gradient(Y_HAND, y_pred), loss.hessian(Y_HAND, y_pred)
    tree = RegressionTree(SplitCriteria(0.0, 0.0), max_depth=1).fit(X_HAND, g, h)
    assert np.allclose(tree.predict(X_HAND), [-4, -4, 4, 4])


def test_hand_example_boosting():
    """Elle hesap: eta=0.5 ile 1. tur [5,5,9,9], 2. tur [4,4,10,10]."""
    model = GradientBoosting(
        SquaredError(), SplitCriteria(0.0, 0.0),
        n_estimators=2, learning_rate=0.5, max_depth=1,
    ).fit(X_HAND, Y_HAND)
    assert np.allclose(model.history[1], [5, 5, 9, 9])
    assert np.allclose(model.history[2], [4, 4, 10, 10])


def main():
    tests = [test_gradient_check, test_leaf_weight_is_minimum,
             test_hand_example_tree, test_hand_example_boosting]
    for test in tests:
        test()
        print(f"  GECTI: {test.__name__}")


if __name__ == "__main__":
    main()
