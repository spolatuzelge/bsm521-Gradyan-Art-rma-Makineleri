"""Deneylerin ortak parcalari: sabit seed, veri uretimi, sekil kaydetme."""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # ekran acmadan dosyaya cizim
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

SEED = 42
OUTPUT_DIR = Path(__file__).resolve().parents[1] / "outputs"

plt.rcParams.update({
    "font.size": 9,
    "axes.grid": True,
    "grid.alpha": 0.3,
    "figure.constrained_layout.use": True,
})


def true_function(x):
    """Veriyi ureten gercek (gurultusuz) dogrusal olmayan fonksiyon."""
    return np.sin(x) + 0.5 * np.sin(3.0 * x)


def make_wave_data(n=150, noise=0.2, seed=SEED):
    """1D dalgali regresyon verisi: y = sin(x) + 0.5 sin(3x) + gurultu.

    Dondurur: X (n, 1) matris ve y (n,) dizi. x'e gore siralidir.
    """
    rng = np.random.default_rng(seed)
    x = np.sort(rng.uniform(0.0, 10.0, n))
    y = true_function(x) + rng.normal(0.0, noise, n)
    return x.reshape(-1, 1), y


def make_grid(n=500):
    """Egrileri cizmek icin 0-10 araliginda duzgun x izgarasi (n, 1)."""
    return np.linspace(0.0, 10.0, n).reshape(-1, 1)


def save_figure(fig, name):
    """Sekli hem vektorel PDF hem 300 DPI PNG olarak outputs/ klasorune yazar."""
    OUTPUT_DIR.mkdir(exist_ok=True)
    fig.savefig(OUTPUT_DIR / f"{name}.pdf")
    fig.savefig(OUTPUT_DIR / f"{name}.png", dpi=300)
    plt.close(fig)
    print(f"  kaydedildi: outputs/{name}.pdf / .png")
