"""Deney 1: Agac sayisi arttikca model dalgali egriye nasil yaklasir?

Calistirma (proje kokunden):
    python -m experiments.exp_boosting_rounds
"""

import matplotlib.pyplot as plt

from experiments.common import (SEED, make_grid, make_wave_data, save_figure,
                                true_function)
from gbdt import GradientBoosting, SplitCriteria, SquaredError

ROUNDS = [0, 1, 2, 5, 20, 100]


def main():
    X, y = make_wave_data(seed=SEED)
    grid = make_grid()

    model = GradientBoosting(
        loss=SquaredError(),
        criteria=SplitCriteria(reg_lambda=1.0, gamma=0.0),
        n_estimators=max(ROUNDS),
        learning_rate=0.3,
        max_depth=2,
    ).fit(X, y)

    staged = list(model.staged_predict(grid))

    fig, axes = plt.subplots(2, 3, figsize=(10, 5), sharex=True, sharey=True)
    for ax, m in zip(axes.ravel(), ROUNDS):
        ax.scatter(X[:, 0], y, s=7, color="0.6", label="eğitim verisi")
        ax.plot(grid[:, 0], true_function(grid[:, 0]), "k--", lw=1,
                label="gerçek fonksiyon")
        ax.plot(grid[:, 0], staged[m], color="C3", lw=1.8, label="model")
        ax.set_title(f"M = {m} ağaç | eğitim kaybı = "
                     f"{model.loss_history[m]:.3f}")
    for ax in axes[1]:
        ax.set_xlabel("x")
    for ax in axes[:, 0]:
        ax.set_ylabel("y")
    axes[0, 0].legend(loc="lower left", fontsize=7)
    save_figure(fig, "fig1_boosting_rounds")

    for m in ROUNDS:
        print(f"  M={m:3d}: egitim kaybi = {model.loss_history[m]:.4f}")


if __name__ == "__main__":
    main()
