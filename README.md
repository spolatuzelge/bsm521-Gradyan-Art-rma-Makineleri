# Gradyan Artirma Makineleri (GBDT ve XGBoost): Sifirdan Gerceklestirme

ISE 521 - Konu 04. Gradient boosting ve XGBoost, yalnizca `numpy` ile sifirdan
yazildi. Her adimin matematigi sentetik bir 1D regresyon probleminde
gorsellestirildi ve sonunda XGBoost kutuphanesiyle karsilastirildi.

## Kurulum

```
python -m venv .venv
.venv\Scripts\activate          # Linux/Mac: source .venv/bin/activate
pip install -r requirements.txt
```

## Tek komutla tum testler, deneyler ve grafikler

```
python run_all.py
```

Tum rastgelelik `np.random.default_rng(42)` ile sabitlenmistir (`experiments/common.py`: `SEED`). `run_all.py` arka arkaya iki kez calistirildiginda tum PNG ciktilari bayt bayt aynidir; konsol ciktisi de (sure sutunlari haric) aynidir. Grafikler
`outputs/` klasorune hem vektorel PDF hem 300 DPI PNG olarak yazilir.

## Etkilesimli arayuz (sunum icin)

```
streamlit run demo_app.py
```

Tarayicida (http://localhost:8501) 8 adimlik bir anlatim acilir: problem, sezgi,
g ve h, Taylor, yaprak agirligi, bolme kazanci, canli boosting, XGBoost
karsilastirmasi. Kaydiricilar `gbdt/` kodunu canli calistirir.

## Yapi

```
gbdt/                      # algoritma (sadece numpy)
  loss.py                  # SquaredError, PseudoHuber: g ve h
  criteria.py              # w* = -G/(H+lambda) ve bolme kazanci (Gain)
  tree.py                  # RegressionTree (g ve h ile buyur, gamma ile budanir)
  booster.py               # GradientBoosting: F_m = F_{m-1} + eta * agac_m
experiments/               # her dosya bir deney, kendi main() fonksiyonu var
  step1..3_*.py            # 4 noktalik elle hesabin kodla dogrulanmasi
  exp_boosting_rounds.py   # Fig. 1: agac sayisi arttikca uyum
  exp_gradient_hessian.py  # Fig. 2-4: g, h ve aykiri deger dayanikliligi
  exp_learning_rate.py     # Fig. 5-6: eta ve artik hata sonumlenmesi
  exp_taylor_leaf.py       # Fig. 7: Taylor, yaprak agirligi, Gain/gamma
  exp_xgboost_compare.py   # Fig. 8: XGBoost ile birebir karsilastirma
tests/test_basics.py       # sayisal gradyan kontrolu ve elle hesap testleri
demo_app.py                # Streamlit arayuzu (canli demo)
outputs/                   # run_all.py calisinca olusur (PDF + PNG), depoya dahil degildir
```

Tek bir deneyi calistirmak icin ornek: `python -m experiments.exp_learning_rate`

## Kod ve denklem eslesmesi

| Denklem | Yer |
|---|---|
| g = dL/dy_hat, h = d2L/dy_hat2 | `gbdt/loss.py` |
| w* = -G / (H + lambda) | `SplitCriteria.leaf_weight` |
| Gain = 1/2 [G_L^2/(H_L+l) + G_R^2/(H_R+l) - G^2/(H+l)] - gamma | `SplitCriteria.gain` |
| F_m = F_{m-1} + eta * f_m | `GradientBoosting.fit` |

## XGBoost ile karsilastirma ozeti

Ayni hiperparametrelerle kendi kodumuz ve XGBoost birebir ayni sonucu
vermez. Fark uc ic kuraldan gelir; bunlar taklit edilince tahmin farki
float32 yuvarlama duzeyine (~3e-7) iner (bkz. `exp_xgboost_compare.py`):

1. XGBoost kodunda kazanc 1/2 carpani olmadan hesaplanir (gamma olcegi 2 kat).
2. Cok kucuk kazancli bolmeler yapilmaz (esik yaklasik 1e-6, deneysel olarak
   bulundu; XGBoost kaynak kodundan dogrulanmadi).
3. gamma, agac buyuduktan sonra budama olarak uygulanir (post-pruning).

## Stil denetimi

```
pip install flake8
flake8 .
```

Ayarlar `.flake8` dosyasindadir (satir uzunlugu 100).
