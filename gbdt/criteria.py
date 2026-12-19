"""XGBoost'un yaprak agirligi ve bolme kazanci formulleri."""


class SplitCriteria:
    """lambda (L2 cezasi) ve gamma (yaprak maliyeti) ile hesap yapar.

    Girdi olarak bir yapraga dusen noktalarin g ve h dizileri verilir.
    """

    def __init__(self, reg_lambda=0.0, gamma=0.0):
        self.reg_lambda = reg_lambda
        self.gamma = gamma

    def leaf_weight(self, g, h):
        """Optimal yaprak agirligi: w* = -G / (H + lambda)."""
        return -g.sum() / (h.sum() + self.reg_lambda)

    def _score(self, g, h):
        """Bir yapragin skoru: G^2 / (H + lambda)."""
        return g.sum() ** 2 / (h.sum() + self.reg_lambda)

    def raw_gain(self, g, h, mask_left):
        """Gamma'siz kazanc: 1/2 [ skor(sol) + skor(sag) - skor(ebeveyn) ].

        mask_left: True olan noktalar sol yaprakta, digerleri sagda.
        """
        score_left = self._score(g[mask_left], h[mask_left])
        score_right = self._score(g[~mask_left], h[~mask_left])
        score_parent = self._score(g, h)
        return 0.5 * (score_left + score_right - score_parent)

    def gain(self, g, h, mask_left):
        """Bolme kazanci: Gain = raw_gain - gamma."""
        return self.raw_gain(g, h, mask_left) - self.gamma
