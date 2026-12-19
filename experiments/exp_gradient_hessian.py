"""Deney 2: Her agac g ve h degerlerini nasil modelliyor?

Uc satirlik sekil: (ust) veri ve tahmin, (orta) -g_i noktalari ve agacin
cikti degeri w, (alt) h_i noktalari.
Kareli hatada h = 1 sabittir. Pseudo-Huber'de h hataya baglidir, bu da
aykiri degerlerin etkisini azaltir.

Calistirma (proje kokunden):
    python -m experiments.exp_gradient_hessian
"""

import matplotlib.pyplot as plt
import numpy as np

from experiments.common import (SEED, make_grid, make_wave_data, save_figure,
                                true_function)
from gbdt import GradientBoosting, PseudoHuber, SplitCriteria, SquaredError


def plot_rounds(model, X, y, grid, rounds, outlier_idx=None):
    """Secilen turlar icin (ust: tahmin, orta: -g ve w, alt: h) cizer."""
    loss = model.loss
    x, gx = X[:, 0], grid[:, 0]
    staged = list(model.staged_predict(grid))

    fig, axes = plt.subplots(3, len(rounds), figsize=(3.3 * len(rounds), 7.5),
                             sharex=True)
    for col, m in enumerate(rounds):
        y_prev = model.history[m - 1]          # agac m'den ONCEKI tahmin
        g = loss.gradient(y, y_prev)
        h = loss.hessian(y, y_prev)
        leaf_output = model.trees[m - 1].predict(grid)

        ax = axes[0, col]
        ax.scatter(x, y, s=7, color="0.6")
        if outlier_idx is not None:
            ax.scatter(x[outlier_idx], y[outlier_idx], s=18, color="C1")
        ax.plot(gx, staged[m - 1], color="C0", label=f"$F_{{{m - 1}}}$")
        ax.plot(gx, staged[m], color="C3", label=f"$F_{{{m}}}$")
        ax.set_title(f"tur m = {m}")
        ax.legend(fontsize=7, loc="lower left")

        ax = axes[1, col]
        ax.scatter(x, -g, s=7, color="C0", label="$-g_i$")
        ax.plot(gx, leaf_output, color="C3", lw=1.6,
                label="ağaç çıktı değeri $w$")
        ax.axhline(0, color="k", lw=0.6)
        ax.legend(fontsize=7, loc="upper right")

        ax = axes[2, col]
        ax.scatter(x, h, s=7, color="C2")
        ax.set_ylim(-0.05, 1.1)
        ax.set_xlabel("x")

    axes[0, 0].set_ylabel("y")
    axes[1, 0].set_ylabel("$-g_i$ ve $w$")
    axes[2, 0].set_ylabel("$h_i$")
    return fig


def main():
    X, y = make_wave_data(seed=SEED)
    grid = make_grid()
    rounds = [1, 2, 5, 20]

    # --- Kareli hata, temiz veri: h = 1 sabit, agac -g'yi (artigi) ogrenir
    model = GradientBoosting(
        SquaredError(), SplitCriteria(reg_lambda=1.0), n_estimators=20,
        learning_rate=0.3, max_depth=2,
    ).fit(X, y)
    fig = plot_rounds(
        model, X, y, grid, rounds,
    )
    save_figure(fig, "fig2_gradient_hessian_squared")

    # --- Pseudo-Huber, aykiri degerli veri: h hataya bagli degisir
    rng = np.random.default_rng(SEED + 7)
    outlier_idx = rng.choice(len(y), size=8, replace=False)
    y_out = y.copy()
    y_out[outlier_idx] += rng.choice([-5.0, 5.0], size=8)

    huber_model = GradientBoosting(
        PseudoHuber(delta=1.0), SplitCriteria(reg_lambda=1.0),
        n_estimators=20, learning_rate=0.3, max_depth=2,
    ).fit(X, y_out)
    fig = plot_rounds(
        huber_model, X, y_out, grid, rounds, outlier_idx=outlier_idx,
    )
    save_figure(fig, "fig3_gradient_hessian_huber")

    # --- Aykiri degerlere dayaniklilik karsilastirmasi (RMSE, gercek egriye)
    se_model = GradientBoosting(
        SquaredError(), SplitCriteria(reg_lambda=1.0), n_estimators=50,
        learning_rate=0.3, max_depth=2,
    ).fit(X, y_out)
    huber_model = GradientBoosting(
        PseudoHuber(delta=1.0), SplitCriteria(reg_lambda=1.0),
        n_estimators=50, learning_rate=0.3, max_depth=2,
    ).fit(X, y_out)

    truth = true_function(grid[:, 0])
    pred_se = se_model.predict(grid)
    pred_hu = huber_model.predict(grid)
    rmse_se = float(np.sqrt(np.mean((pred_se - truth) ** 2)))
    rmse_hu = float(np.sqrt(np.mean((pred_hu - truth) ** 2)))
    print(f"  aykiri degerli veride gercek egriye RMSE: "
          f"kareli hata={rmse_se:.3f}, pseudo-huber={rmse_hu:.3f}")

    fig, ax = plt.subplots(figsize=(6.5, 3.8))
    ax.scatter(X[:, 0], y_out, s=7, color="0.6", label="veri")
    ax.scatter(X[outlier_idx, 0], y_out[outlier_idx], s=22, color="C1",
               label="aykırı değer")
    ax.plot(grid[:, 0], truth, "k--", lw=1, label="gerçek fonksiyon")
    ax.plot(grid[:, 0], pred_se, color="C0",
            label=f"kareli hata (RMSE={rmse_se:.3f})")
    ax.plot(grid[:, 0], pred_hu, color="C3",
            label=f"pseudo-Huber (RMSE={rmse_hu:.3f})")
    ax.set_xlabel("x")
    ax.set_ylabel("y")
    ax.set_title("Aykırı değerlerde kayıp seçimi (M=50, $\\eta$=0.3)")
    ax.legend(fontsize=7)
    save_figure(fig, "fig4_outlier_robustness")


if __name__ == "__main__":
    main()
