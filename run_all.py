"""Tum testleri ve deneyleri tek komutla calistirir, sekilleri outputs/ a yazar.

Calistirma:
    python run_all.py
"""

import time

from experiments import (exp_boosting_rounds, exp_gradient_hessian,
                         exp_learning_rate, exp_taylor_leaf,
                         exp_xgboost_compare, step1_hand_check,
                         step2_single_tree, step3_boosting_loop)
from tests import test_basics

STEPS = [
    ("Birim testler", test_basics.main),
    ("Adim 1: elle hesap dogrulamasi", step1_hand_check.main),
    ("Adim 2: tek agac", step2_single_tree.main),
    ("Adim 3: boosting dongusu", step3_boosting_loop.main),
    ("Deney 1: agac sayisi", exp_boosting_rounds.main),
    ("Deney 2: gradyan ve hessian", exp_gradient_hessian.main),
    ("Deney 3: ogrenme orani", exp_learning_rate.main),
    ("Deney 4: Taylor, yaprak, gain", exp_taylor_leaf.main),
    ("Deney 5: XGBoost karsilastirmasi", exp_xgboost_compare.main),
]


def main():
    for name, run in STEPS:
        print(f"\n=== {name} ===")
        start = time.perf_counter()
        run()
        print(f"  ({time.perf_counter() - start:.1f} sn)")


if __name__ == "__main__":
    main()
