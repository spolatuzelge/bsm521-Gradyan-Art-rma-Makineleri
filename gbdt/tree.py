"""Regresyon agaci: g ve h degerlerine gore buyutulur (XGBoost mantigi)."""

import numpy as np


class Node:
    """Agacin bir dugumu. Yaprak ise sadece weight dolu olur."""

    def __init__(self, weight=None, feature=None, threshold=None,
                 left=None, right=None):
        self.weight = weight        # yaprak degeri w*
        self.feature = feature      # bolme yapilan ozellik indeksi
        self.threshold = threshold  # x[feature] <= threshold ise sola
        self.left = left
        self.right = right

    def is_leaf(self):
        return self.weight is not None


class RegressionTree:
    """Tek bir agac. Hedef y degil, g ve h'dir.

    criteria: SplitCriteria (lambda, gamma burada tutulur)
    max_depth: agacin en fazla derinligi
    min_child_weight: bir yaprakta en az bu kadar H toplami olmali
    min_gain: bundan kucuk kazancli bolmeler yapilmaz
    post_prune: gamma'yi buyuduktan SONRA budama olarak uygula (XGBoost gibi).
        False ise gamma buyurken uygulanir: Gain = raw_gain - gamma > 0 degilse
        o dalda hemen durulur.
    """

    def __init__(self, criteria, max_depth=3, min_child_weight=1.0,
                 min_gain=0.0, post_prune=False):
        self.criteria = criteria
        self.max_depth = max_depth
        self.min_child_weight = min_child_weight
        self.min_gain = min_gain
        self.post_prune = post_prune
        self.root = None

    def fit(self, X, g, h):
        """X: (n, d) matris, g ve h: (n,) diziler."""
        self.root = self._build(X, g, h, depth=0)
        return self

    def predict(self, X):
        """Her satir icin yaprak degerini dondurur."""
        return np.array([self._predict_row(row, self.root) for row in X])

    def describe(self):
        """Agaci metin olarak yazar (sunum ve hata ayiklama icin)."""
        return "\n".join(self._describe(self.root, indent=0))

    # ---------------- ic metotlar ----------------

    def _build(self, X, g, h, depth):
        """Bolme bul, ikiye ayir, her yarim icin tekrarla (ozyineleme)."""
        split = None
        if depth < self.max_depth:
            split = self._best_split(X, g, h)

        # Bolme yoksa yaprak: w* = -G / (H + lambda)
        if split is None:
            return Node(weight=self.criteria.leaf_weight(g, h))

        feature, threshold, mask_left, gain = split
        left = self._build(X[mask_left], g[mask_left], h[mask_left], depth + 1)
        right = self._build(X[~mask_left], g[~mask_left], h[~mask_left],
                            depth + 1)

        # Sonradan budama: iki cocuk da yaprak ve kazanc gamma'dan kucukse
        # bolmeyi geri al (gain burada gamma'siz kazanctir).
        if (self.post_prune and left.is_leaf() and right.is_leaf()
                and gain < self.criteria.gamma):
            return Node(weight=self.criteria.leaf_weight(g, h))

        return Node(feature=feature, threshold=threshold,
                    left=left, right=right)

    def _split_gain(self, g, h, mask_left):
        """Bolme puani. Buyurken-budama: gamma dahil. Sonradan-budama: gamma'siz."""
        if self.post_prune:
            return self.criteria.raw_gain(g, h, mask_left)
        return self.criteria.gain(g, h, mask_left)

    def _best_split(self, X, g, h):
        """En yuksek kazanci veren (ozellik, esik, maske, kazanc). Yoksa None."""
        best_gain = self.min_gain  # bunu gecemeyen bolme yapilmaz
        best = None

        for feature in range(X.shape[1]):
            values = np.unique(X[:, feature])
            # Esikler: ardisik farkli degerlerin orta noktalari
            thresholds = (values[:-1] + values[1:]) / 2.0

            for threshold in thresholds:
                mask_left = X[:, feature] <= threshold

                # Her iki yaprakta da yeterli H toplami olmali
                if (h[mask_left].sum() < self.min_child_weight
                        or h[~mask_left].sum() < self.min_child_weight):
                    continue

                gain = self._split_gain(g, h, mask_left)
                if gain > best_gain:
                    best_gain = gain
                    best = (feature, threshold, mask_left, gain)

        return best

    def _predict_row(self, row, node):
        """Yaprağa ulasana kadar sola/saga in."""
        if node.is_leaf():
            return node.weight
        if row[node.feature] <= node.threshold:
            return self._predict_row(row, node.left)
        return self._predict_row(row, node.right)

    def _describe(self, node, indent):
        pad = "  " * indent
        if node.is_leaf():
            return [f"{pad}yaprak: w = {node.weight:.3f}"]
        lines = [f"{pad}x[{node.feature}] <= {node.threshold:.3f} ?"]
        lines += self._describe(node.left, indent + 1)
        lines += self._describe(node.right, indent + 1)
        return lines
