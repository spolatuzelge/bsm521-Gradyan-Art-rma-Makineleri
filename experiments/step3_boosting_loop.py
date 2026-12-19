"""Adim 3: Boosting dongusu, 4 noktalik elle ornegin kodla dogrulanmasi.

Calistirma (proje kokunden):
    python -m experiments.step3_boosting_loop
"""

import numpy as np

from gbdt import GradientBoosting, SplitCriteria, SquaredError


def run(X, y, learning_rate, n_estimators):
    model = GradientBoosting(
        loss=SquaredError(),
        criteria=SplitCriteria(reg_lambda=0.0, gamma=0.0),
        n_estimators=n_estimators,
        learning_rate=learning_rate,
        max_depth=1,
    )
    return model.fit(X, y)


def main():
    X = np.array([[1.0], [2.0], [3.0], [4.0]])
    y = np.array([2.0, 4.0, 10.0, 12.0])

    for eta in [0.5, 1.0]:
        print(f"--- eta = {eta} ---")
        model = run(X, y, learning_rate=eta, n_estimators=3)
        for m, y_pred in enumerate(model.history):
            residual = y - y_pred
            print(f"tur {m}: tahmin={y_pred}, artik={residual}, "
                  f"kayip={model.loss_history[m]:.4f}")
        print()


if __name__ == "__main__":
    main()
