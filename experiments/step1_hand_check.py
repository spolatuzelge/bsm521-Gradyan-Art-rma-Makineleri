"""Adim 1: Elle yaptigimiz 4 noktalik ornegin kodla dogrulanmasi.

Calistirma (proje kokunden):
    python -m experiments.step1_hand_check
"""

import numpy as np

from gbdt import SplitCriteria, SquaredError


def main():
    x = np.array([1.0, 2.0, 3.0, 4.0])
    y = np.array([2.0, 4.0, 10.0, 12.0])

    # Tur 0: baslangic tahmini (ortalama = 7), sonra g ve h
    loss = SquaredError()
    y_pred = np.full_like(y, loss.initial_prediction(y))
    g = loss.gradient(y, y_pred)
    h = loss.hessian(y, y_pred)
    print("baslangic tahmini:", y_pred)
    print("g:", g)
    print("h:", h)

    # Her olasi esik icin bolme kazanci (lambda=0, gamma=0)
    criteria = SplitCriteria(reg_lambda=0.0, gamma=0.0)
    print("\nBolme kazanclari:")
    for threshold in [1.0, 2.0, 3.0]:
        gain = criteria.gain(g, h, x <= threshold)
        print(f"  x <= {threshold}: Gain = {gain:.2f}")

    # En iyi bolme (x <= 2) icin yaprak agirliklari
    left = x <= 2.0
    w_left = criteria.leaf_weight(g[left], h[left])
    w_right = criteria.leaf_weight(g[~left], h[~left])
    print(f"\nw_sol = {w_left:.2f}, w_sag = {w_right:.2f}")

    # lambda etkisi
    regularized = SplitCriteria(reg_lambda=1.0)
    w_left_reg = regularized.leaf_weight(g[left], h[left])
    print(f"lambda=1 iken w_sol = {w_left_reg:.2f}")


if __name__ == "__main__":
    main()
