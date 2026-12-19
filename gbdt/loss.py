"""Kayip fonksiyonlari ve turevleri (g ve h).

Her kayip sinifi ayni arayuze sahiptir:
    initial_prediction(y), pointwise(y, y_pred), value(y, y_pred),
    gradient(y, y_pred), hessian(y, y_pred)
"""

import numpy as np


class SquaredError:
    """Kareli hata: L(y, y_pred) = 1/2 (y - y_pred)^2."""

    def initial_prediction(self, y):
        """Baslangic tahmini F0: kaybi en kucuk yapan sabit = ortalama."""
        return float(np.mean(y))

    def pointwise(self, y, y_pred):
        """Her nokta icin ayri kayip."""
        return 0.5 * (y - y_pred) ** 2

    def value(self, y, y_pred):
        """Ortalama kayip."""
        return float(np.mean(self.pointwise(y, y_pred)))

    def gradient(self, y, y_pred):
        """g = dL/dy_pred = y_pred - y  (birinci turev, egim)."""
        return y_pred - y

    def hessian(self, y, y_pred):
        """h = d2L/dy_pred2 = 1  (ikinci turev, egrilik)."""
        return np.ones_like(y, dtype=float)


class PseudoHuber:
    """Pseudo-Huber: L = delta^2 (sqrt(1 + (r/delta)^2) - 1), r = y_pred - y.

    Kucuk hatalarda kareli hata, buyuk hatalarda dogrusal davranir
    (aykiri degerlere dayanikli). Hessian sabit degildir: h hatayla degisir,
    bu yuzden XGBoost'un h kullanmasinin neden onemli oldugunu gosterir.
    """

    def __init__(self, delta=1.0):
        self.delta = delta

    def initial_prediction(self, y):
        """Mutlak hata benzeri kayiplarda iyi baslangic: medyan."""
        return float(np.median(y))

    def pointwise(self, y, y_pred):
        z = (y_pred - y) / self.delta
        return self.delta ** 2 * (np.sqrt(1.0 + z ** 2) - 1.0)

    def value(self, y, y_pred):
        return float(np.mean(self.pointwise(y, y_pred)))

    def gradient(self, y, y_pred):
        """g = r / sqrt(1 + (r/delta)^2)."""
        r = y_pred - y
        return r / np.sqrt(1.0 + (r / self.delta) ** 2)

    def hessian(self, y, y_pred):
        """h = (1 + (r/delta)^2)^(-3/2)."""
        r = y_pred - y
        return (1.0 + (r / self.delta) ** 2) ** (-1.5)
