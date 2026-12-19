"""Adim 2: Tek bir agacin 4 noktalik ornekte kurulmasi.

Calistirma (proje kokunden):
    python -m experiments.step2_single_tree
"""

import numpy as np

from gbdt import RegressionTree, SplitCriteria, SquaredError


def build_tree(X, g, h, reg_lambda, gamma, max_depth):
    criteria = SplitCriteria(reg_lambda=reg_lambda, gamma=gamma)
    tree = RegressionTree(criteria, max_depth=max_depth)
    return tree.fit(X, g, h)


def main():
    X = np.array([[1.0], [2.0], [3.0], [4.0]])  # (n=4, d=1)
    y = np.array([2.0, 4.0, 10.0, 12.0])

    loss = SquaredError()
    y_pred = np.full_like(y, loss.initial_prediction(y))
    g = loss.gradient(y, y_pred)
    h = loss.hessian(y, y_pred)

    print("--- max_depth=1, lambda=0, gamma=0 ---")
    tree = build_tree(X, g, h, reg_lambda=0.0, gamma=0.0, max_depth=1)
    print(tree.describe())
    print("agacin cikti degerleri:", tree.predict(X))

    print("\n--- max_depth=2, lambda=0, gamma=0 ---")
    tree = build_tree(X, g, h, reg_lambda=0.0, gamma=0.0, max_depth=2)
    print(tree.describe())

    print("\n--- max_depth=2, lambda=0, gamma=40 (butun bolmeler budanir) ---")
    tree = build_tree(X, g, h, reg_lambda=0.0, gamma=40.0, max_depth=2)
    print(tree.describe())


if __name__ == "__main__":
    main()
