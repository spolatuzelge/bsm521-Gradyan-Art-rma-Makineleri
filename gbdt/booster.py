"""Boosting dongusu: agaclari art arda ekleyerek modeli kurar."""

import numpy as np

from .tree import RegressionTree


class GradientBoosting:
    """F_m(x) = F_{m-1}(x) + eta * agac_m(x).

    loss: SquaredError gibi bir kayip nesnesi
    criteria: SplitCriteria (lambda, gamma)
    n_estimators: kac agac eklenecek (tur sayisi M)
    learning_rate: ogrenme orani eta
    """

    def __init__(self, loss, criteria, n_estimators=10, learning_rate=0.5,
                 max_depth=3, min_child_weight=1.0, min_gain=0.0,
                 post_prune=False):
        self.min_gain = min_gain
        self.post_prune = post_prune
        self.loss = loss
        self.criteria = criteria
        self.n_estimators = n_estimators
        self.learning_rate = learning_rate
        self.max_depth = max_depth
        self.min_child_weight = min_child_weight

        self.base_prediction = None
        self.trees = []
        self.history = []       # her turun sonundaki egitim tahminleri
        self.loss_history = []  # her turun sonundaki ortalama kayip

    def fit(self, X, y):
        """Boosting dongusu (Friedman): her turda g, h -> agac -> guncelleme.

        Rapor eslesmesi: F_0 = argmin_c sum L(y_i, c);
        g_i = dL/dF, h_i = d2L/dF2 (Bolum III);
        F_m = F_{m-1} + eta * f_m, f_m, g ve h ile kurulan agac.
        """
        self.trees, self.history, self.loss_history = [], [], []

        # Tur 0: baslangic tahmini F0 (kareli hatada ortalama)
        self.base_prediction = self.loss.initial_prediction(y)
        y_pred = np.full(len(y), self.base_prediction)
        self._record(y, y_pred)

        for _ in range(self.n_estimators):
            # 1) g ve h, mevcut tahmine gore hesaplanir
            g = self.loss.gradient(y, y_pred)
            h = self.loss.hessian(y, y_pred)

            # 2) Agac, hedef olarak g ve h'yi kullanarak kurulur
            tree = RegressionTree(self.criteria, self.max_depth,
                                  self.min_child_weight, self.min_gain,
                                  self.post_prune)
            tree.fit(X, g, h)

            # 3) Tahmin guncellenir: y_pred += eta * agac(x)
            y_pred = y_pred + self.learning_rate * tree.predict(X)

            self.trees.append(tree)
            self._record(y, y_pred)
        return self

    def predict(self, X, n_trees=None):
        """Ilk n_trees agacla tahmin (None ise hepsi)."""
        trees = self.trees if n_trees is None else self.trees[:n_trees]
        y_pred = np.full(len(X), self.base_prediction)
        for tree in trees:
            y_pred = y_pred + self.learning_rate * tree.predict(X)
        return y_pred

    def staged_predict(self, X):
        """Sirayla F_0, F_1, ..., F_M tahminlerini uretir (tur tur izleme)."""
        y_pred = np.full(len(X), self.base_prediction)
        yield y_pred.copy()
        for tree in self.trees:
            y_pred = y_pred + self.learning_rate * tree.predict(X)
            yield y_pred.copy()

    def _record(self, y, y_pred):
        self.history.append(y_pred.copy())
        self.loss_history.append(self.loss.value(y, y_pred))
