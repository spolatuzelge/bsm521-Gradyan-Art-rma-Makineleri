"""Deney 5: Kendi kodumuz ile XGBoost kutuphanesinin karsilastirmasi.

Ayni veri ve ayni hiperparametrelerle iki model egitilir. Iki karsilastirma:
  - "ayni ayar": hiperparametreler birebir ayni
  - "XGBoost kurali": XGBoost'un koddaki uc ic kurali taklit edilir:
      1) Kazanc 1/2 carpani OLMADAN hesaplanir, yani gamma_xgb = 2 * gamma_makale
      2) Cok kucuk kazancli bolmeler yapilmaz (kRtEps = 1e-6, yine 1/2'siz olcekte)
      3) gamma, agac buyuduktan SONRA budama olarak uygulanir (post_prune)

Calistirma (proje kokunden):
    python -m experiments.exp_xgboost_compare
"""

import time

import matplotlib.pyplot as plt
import numpy as np
from xgboost import XGBRegressor

from experiments.common import SEED, make_grid, make_wave_data, save_figure
from gbdt import GradientBoosting, SplitCriteria, SquaredError

XGB_MIN_GAIN = 1e-6  # XGBoost kaynak kodundaki kRtEps (1/2'siz olcekte)

CONFIGS = [
    {"eta": 0.3, "depth": 3, "lam": 1.0, "gamma": 0.0, "n": 50},
    {"eta": 0.3, "depth": 3, "lam": 0.0, "gamma": 0.0, "n": 50},
    {"eta": 0.1, "depth": 4, "lam": 5.0, "gamma": 0.0, "n": 100},
    {"eta": 0.3, "depth": 3, "lam": 1.0, "gamma": 1.0, "n": 50},
    {"eta": 0.3, "depth": 3, "lam": 1.0, "gamma": 5.0, "n": 50},
]


def fit_ours(X, y, cfg, xgboost_rules=False):
    """xgboost_rules=True ise gamma ve esik, XGBoost'un olcegine cevrilir."""
    gamma = cfg["gamma"] / 2.0 if xgboost_rules else cfg["gamma"]
    min_gain = XGB_MIN_GAIN / 2.0 if xgboost_rules else 0.0
    return GradientBoosting(
        SquaredError(), SplitCriteria(cfg["lam"], gamma),
        n_estimators=cfg["n"], learning_rate=cfg["eta"],
        max_depth=cfg["depth"], min_child_weight=1.0, min_gain=min_gain,
        post_prune=xgboost_rules,
    ).fit(X, y)


def fit_xgboost(X, y, cfg):
    return XGBRegressor(
        n_estimators=cfg["n"], learning_rate=cfg["eta"],
        max_depth=cfg["depth"], reg_lambda=cfg["lam"], gamma=cfg["gamma"],
        min_child_weight=1.0, base_score=float(np.mean(y)),
        tree_method="exact", n_jobs=1, random_state=SEED,
    ).fit(X, y)


def max_diff(a, b, X):
    return float(np.max(np.abs(a.predict(X) - b.predict(X))))


def main():
    X, y = make_wave_data(seed=SEED)
    grid = make_grid()

    print(f"  {'eta':>4} {'derinlik':>8} {'lambda':>6} {'gamma':>5} | "
          f"{'fark (ayni ayar)':>16} {'fark (XGB kurali)':>17} | "
          f"{'sure ours':>9} {'sure xgb':>8}")
    shown = None
    for cfg in CONFIGS:
        t0 = time.perf_counter()
        ours_plain = fit_ours(X, y, cfg)
        t_ours = time.perf_counter() - t0
        ours_matched = fit_ours(X, y, cfg, xgboost_rules=True)

        t0 = time.perf_counter()
        xgb = fit_xgboost(X, y, cfg)
        t_xgb = time.perf_counter() - t0

        print(f"  {cfg['eta']:>4} {cfg['depth']:>8} {cfg['lam']:>6} "
              f"{cfg['gamma']:>5} | {max_diff(ours_plain, xgb, X):>16.2e} "
              f"{max_diff(ours_matched, xgb, X):>17.2e} | "
              f"{t_ours:>8.3f}s {t_xgb:>7.3f}s")
        if shown is None:
            shown = (ours_plain, ours_matched, xgb)

    ours_plain, ours_matched, xgb = shown
    pred_xgb = xgb.predict(grid)

    fig, axes = plt.subplots(1, 2, figsize=(10, 3.6))
    axes[0].scatter(X[:, 0], y, s=7, color="0.6", label="veri")
    axes[0].plot(grid[:, 0], ours_matched.predict(grid), color="C3", lw=2,
                 label="kendi kodumuz (XGBoost kuralı)")
    axes[0].plot(grid[:, 0], pred_xgb, "k--", lw=1.2, label="XGBoost")
    axes[0].set_xlabel("x")
    axes[0].set_ylabel("y")
    axes[0].set_title("Tahminler ($\\eta$=0.3, derinlik=3, $\\lambda$=1)")
    axes[0].legend(fontsize=7)

    for model, label, color in [(ours_plain, "aynı ayar", "C1"),
                                (ours_matched, "XGBoost kuralı", "C0")]:
        diff = np.abs(model.predict(grid) - pred_xgb) + 1e-12
        axes[1].semilogy(grid[:, 0], diff, color=color, label=label)
    axes[1].set_xlabel("x")
    axes[1].set_ylabel("$|\\hat y_{ours}-\\hat y_{xgb}|$")
    axes[1].set_title("Mutlak fark (log ölçek)")
    axes[1].legend(fontsize=7)
    save_figure(fig, "fig8_xgboost_compare")


if __name__ == "__main__":
    main()
