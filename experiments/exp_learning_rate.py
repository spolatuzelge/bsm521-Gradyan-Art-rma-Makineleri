"""Deney 3: Ogrenme orani (eta) kuculdukce artik hatalar nasil sonumlenir?

Calistirma (proje kokunden):
    python -m experiments.exp_learning_rate
"""

import matplotlib.pyplot as plt
import numpy as np

from experiments.common import SEED, make_wave_data, save_figure
from gbdt import GradientBoosting, SplitCriteria, SquaredError

ETAS = [1.0, 0.3, 0.1, 0.03]
N_ESTIMATORS = 200
HEATMAP_ROUNDS = 50


def fit_model(X, y, eta):
    return GradientBoosting(
        SquaredError(), SplitCriteria(reg_lambda=1.0),
        n_estimators=N_ESTIMATORS, learning_rate=eta, max_depth=2,
    ).fit(X, y)


def main():
    X, y = make_wave_data(seed=SEED)
    X_test, y_test = make_wave_data(n=300, seed=SEED + 1)
    loss = SquaredError()

    models = {eta: fit_model(X, y, eta) for eta in ETAS}

    # --- Sekil A: egitim ve test kaybi egrileri
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.6), sharey=True)
    for eta, model in models.items():
        test_loss = [loss.value(y_test, p) for p in model.staged_predict(X_test)]
        axes[0].plot(model.loss_history, label=f"$\\eta$={eta}")
        axes[1].plot(test_loss, label=f"$\\eta$={eta}")
        best = int(np.argmin(test_loss))
        print(f"  eta={eta:<5}: son egitim kaybi={model.loss_history[-1]:.4f}, "
              f"en iyi test kaybi={min(test_loss):.4f} (tur {best})")
    for ax, name in zip(axes, ["eğitim", "test"]):
        ax.set_yscale("log")
        ax.set_xlabel("tur sayısı $M$")
        ax.set_title(f"{name} kaybı")
        ax.legend(fontsize=7)
    axes[0].set_ylabel("ortalama kayıp (log ölçek)")
    save_figure(fig, "fig5_learning_rate_loss")

    # --- Sekil B: artik hatalarin x uzayinda sonumlenme profili
    x = X[:, 0]
    fig, axes = plt.subplots(1, len(ETAS), figsize=(3.1 * len(ETAS), 3.8),
                             sharey=True)
    for ax, (eta, model) in zip(axes, models.items()):
        residuals = np.array([y - p for p in model.history[:HEATMAP_ROUNDS + 1]])
        image = ax.imshow(
            residuals, aspect="auto", cmap="coolwarm", vmin=-1.5, vmax=1.5,
            interpolation="nearest",
            extent=[x.min(), x.max(), HEATMAP_ROUNDS + 0.5, -0.5],
        )
        ax.set_title(f"$\\eta$={eta}")
        ax.set_xlabel("x")
        ax.grid(False)
    axes[0].set_ylabel("tur m")
    fig.colorbar(image, ax=axes, label="artık $y_i-F_m(x_i)$", shrink=0.9)
    save_figure(fig, "fig6_learning_rate_residual_heatmap")


if __name__ == "__main__":
    main()
