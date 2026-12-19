"""Deney 4: XGBoost'un matematiginin sayisal dogrulamasi.

(A) Taylor: kaybin 1. ve 2. derece yaklasimi (kayip: pseudo-Huber).
(B) Yaprak amaci G*w + 1/2 (H + lambda) w^2 ve kapali form w* = -G/(H+lambda).
(C) Bolme kazanci (Gain) esige gore, gamma'nin budama etkisi.

Calistirma (proje kokunden):
    python -m experiments.exp_taylor_leaf
"""

import matplotlib.pyplot as plt
import numpy as np

from experiments.common import SEED, make_wave_data, save_figure
from gbdt import PseudoHuber, SplitCriteria, SquaredError


def plot_taylor(ax):
    """(A) L(y, y_hat + f) ile Taylor yaklasimlari (y = 0, y_hat = 0.5).

    y_hat = 0.5 secildi: egrilik (h) belirgin, 2. derece terimin farki gorunur.
    """
    loss = PseudoHuber(delta=1.0)
    y_hat = 0.5
    y0, yhat0 = np.array([0.0]), np.array([y_hat])
    f = np.linspace(-4.0, 4.0, 400)

    exact = loss.pointwise(np.zeros_like(f), y_hat + f)
    base = loss.pointwise(y0, yhat0)[0]
    g0 = loss.gradient(y0, yhat0)[0]
    h0 = loss.hessian(y0, yhat0)[0]
    first = base + g0 * f
    second = base + g0 * f + 0.5 * h0 * f ** 2

    ax.plot(f, exact, "k", lw=2, label="gerçek kayıp")
    ax.plot(f, first, "C0--", label="1. derece (sadece $g$)")
    ax.plot(f, second, "C3-.", label="2. derece ($g$ ve $h$)")
    ax.set_ylim(-0.5, 3.0)
    ax.set_xlabel("adım $f$")
    ax.set_ylabel("$L(y,\\hat y+f)$")
    ax.set_title(f"(A) Taylor yaklaşımı ($y$=0, $\\hat y$={y_hat})")
    ax.legend(fontsize=7)
    print(f"  (A) y=0, y_hat={y_hat}: g={g0:.3f}, h={h0:.3f}")


def plot_leaf_objective(ax, g, h, leaf_mask):
    """(B) Yaprak amac parabolu ve kapali form w* ile sayisal minimum."""
    G, H = g[leaf_mask].sum(), h[leaf_mask].sum()
    w_open = -G / H
    w = np.linspace(min(0.0, w_open) - 0.5, max(0.0, w_open) + 0.5, 2000)

    for reg_lambda, color in [(0.0, "C0"), (20.0, "C1")]:
        objective = G * w + 0.5 * (H + reg_lambda) * w ** 2
        w_star = SplitCriteria(reg_lambda).leaf_weight(g[leaf_mask],
                                                       h[leaf_mask])
        w_numeric = w[np.argmin(objective)]
        ax.plot(w, objective, color=color, label=f"$\\lambda$={reg_lambda:g}")
        ax.plot(w_star, G * w_star + 0.5 * (H + reg_lambda) * w_star ** 2,
                "o", color=color, label=f"$w^*$={w_star:.3f}")
        print(f"  (B) lambda={reg_lambda:g}: kapali form w*={w_star:.4f}, "
              f"sayisal minimum={w_numeric:.4f}")
    ax.set_xlabel("yaprak ağırlığı $w$")
    ax.set_ylabel("yaprak amacı")
    ax.set_title(f"(B) $G$={G:.1f}, $H$={H:.0f}")
    ax.legend(fontsize=7)


def plot_gain(ax, x, g, h):
    """(C) Her esik icin Gain, farkli gamma degerleri."""
    values = np.unique(x)
    thresholds = (values[:-1] + values[1:]) / 2.0
    zero_gamma = SplitCriteria(0.0, 0.0)
    gains = np.array([zero_gamma.gain(g, h, x <= t) for t in thresholds])
    max_gain = gains.max()

    for gamma, color in [(0.0, "C0"), (0.5 * max_gain, "C1"),
                         (1.2 * max_gain, "C3")]:
        ax.plot(thresholds, gains - gamma, color=color,
                label=f"$\\gamma$={gamma:.1f}")
    ax.axhline(0, color="k", lw=0.8)
    ax.set_xlabel("eşik $t$ (bölme: $x\\leq t$)")
    ax.set_ylabel("Gain")
    ax.set_title("(C) Gain<0 ise bölme yapılmaz")
    ax.legend(fontsize=7)
    best = int(np.argmax(gains))
    print(f"  (C) en iyi esik t={thresholds[best]:.3f}, "
          f"ham kazanc={max_gain:.3f}")


def main():
    X, y = make_wave_data(seed=SEED)
    x = X[:, 0]

    loss = SquaredError()
    y_pred = np.full_like(y, loss.initial_prediction(y))
    g, h = loss.gradient(y, y_pred), loss.hessian(y, y_pred)

    fig, axes = plt.subplots(1, 3, figsize=(11, 3.5))
    plot_taylor(axes[0])
    plot_leaf_objective(axes[1], g, h, leaf_mask=x <= 3.0)
    plot_gain(axes[2], x, g, h)
    save_figure(fig, "fig7_taylor_leaf_gain")


if __name__ == "__main__":
    main()
