"""Sunum arayuzu: gradient boosting ve XGBoost'u adim adim, etkilesimli anlatir.

Arayuz, gbdt/ klasorundeki gercek kodu canli calistirir (taklit degil).

Calistirma (proje kokunden):
    streamlit run demo_app.py
"""

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import streamlit as st  # noqa: E402

from experiments.common import SEED, make_grid, make_wave_data, true_function  # noqa: E402
from experiments.exp_xgboost_compare import fit_ours, fit_xgboost  # noqa: E402
from gbdt import (GradientBoosting, PseudoHuber, RegressionTree,  # noqa: E402
                  SplitCriteria, SquaredError)

X_HAND = np.array([[1.0], [2.0], [3.0], [4.0]])
Y_HAND = np.array([2.0, 4.0, 10.0, 12.0])


# ------------------------------------------------------------------ yardimcilar
def show(fig):
    st.pyplot(fig)
    plt.close(fig)


def talking_points(*points):
    with st.expander("Bu sayfada ne söyleyeceğim?"):
        for point in points:
            st.markdown(f"- {point}")


def make_loss(name, delta=1.0):
    return SquaredError() if name == "Kareli hata" else PseudoHuber(delta)


def loss_picker(key):
    name = st.radio("Kayıp fonksiyonu", ["Kareli hata", "Pseudo-Huber"],
                    horizontal=True, key=f"loss_{key}")
    delta = 1.0
    if name == "Pseudo-Huber":
        delta = st.slider("δ (Pseudo-Huber)", 0.5, 3.0, 1.0, 0.25, key=f"delta_{key}")
    return make_loss(name, delta)


@st.cache_data
def wave_data():
    return make_wave_data(seed=SEED)


def first_round_gradients():
    """Kareli hata, tur 0: baslangic tahmini ortalama, g ve h."""
    X, y = wave_data()
    loss = SquaredError()
    y_pred = np.full_like(y, loss.initial_prediction(y))
    return X, y, loss.gradient(y, y_pred), loss.hessian(y, y_pred)


@st.cache_resource(show_spinner="Model eğitiliyor...")
def fit_boosting(loss_name, delta, n, eta, depth, lam, gamma, outliers):
    X, y = make_wave_data(seed=SEED)
    outlier_idx = np.array([], dtype=int)
    if outliers:
        rng = np.random.default_rng(SEED + 7)
        outlier_idx = rng.choice(len(y), size=8, replace=False)
        y = y.copy()
        y[outlier_idx] += rng.choice([-5.0, 5.0], size=8)
    model = GradientBoosting(
        make_loss(loss_name, delta), SplitCriteria(lam, gamma),
        n_estimators=n, learning_rate=eta, max_depth=depth,
    ).fit(X, y)
    return model, X, y, outlier_idx


# --------------------------------------------------------------------- sayfalar
def page_intro():
    st.header("0. Problem: dalgalı bir eğriyi öğrenmek")
    st.markdown(
        "Elimizde **x** (girdi) ve **y** (doğru cevap) var. Amaç, yeni bir x için "
        "y'yi tahmin eden bir **model** bulmak. Veriyi kendimiz ürettik, yani "
        "doğru cevabı biliyoruz:"
    )
    st.latex(r"y = \sin(x) + 0.5\sin(3x) + \text{gürültü}")
    X, y = wave_data()
    grid = make_grid()
    fig, ax = plt.subplots(figsize=(9, 3.6))
    ax.scatter(X[:, 0], y, s=9, color="0.55", label="eğitim verisi")
    ax.plot(grid[:, 0], true_function(grid[:, 0]), "k--", lw=1.3, label="gerçek fonksiyon")
    ax.set_xlabel("x")
    ax.set_ylabel("y")
    ax.legend()
    show(fig)
    st.markdown(
        "- **Model:** x'ten y'yi tahmin eden kural.\n"
        "- **Kayıp:** tahminin ne kadar kötü olduğunu ölçen sayı.\n"
        "- **Karar ağacı:** veriyi gruplara bölüp grubun ortalamasını söyler.\n"
        "- **Boosting:** küçük ağaçları sırayla ekle, her biri öncekinin hatasını düzeltsin."
    )
    talking_points(
        "Tek ağaç kaba kalır, derin ağaç ezberler.",
        "Veriyi kendimiz ürettiğimiz için doğru cevabı biliyoruz: modelin gerçekten "
        "öğrenip öğrenmediğini net görebiliriz (kontrollü deney).",
    )


def page_intuition():
    st.header("1. Sezgi: hatayı tahmin eden ağaçlar")
    st.markdown("4 noktalı küçük örnek. Her turda ağaç **hatayı** tahmin eder, düzeltmenin "
                "η kadarı modele eklenir:")
    st.latex(r"F_m(x) = F_{m-1}(x) + \eta\, f_m(x)")
    col1, col2 = st.columns(2)
    eta = col1.slider("Öğrenme oranı η", 0.1, 1.0, 0.5, 0.05)
    rounds = col2.slider("Kaç tur gösterilsin", 0, 6, 2)

    model = GradientBoosting(
        SquaredError(), SplitCriteria(0.0, 0.0), n_estimators=6,
        learning_rate=eta, max_depth=1,
    ).fit(X_HAND, Y_HAND)

    table = {"x": X_HAND[:, 0], "y": Y_HAND}
    for m in range(rounds + 1):
        table[f"F{m}"] = np.round(model.history[m], 2)
        table[f"hata{m}"] = np.round(Y_HAND - model.history[m], 2)
    st.dataframe(pd.DataFrame(table), hide_index=True)
    st.caption("hata = y − tahmin. F0 = ortalama (7). Her turda hatalar küçülür.")

    grid = np.linspace(0.5, 4.5, 200).reshape(-1, 1)
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.4))
    axes[0].scatter(X_HAND[:, 0], Y_HAND, s=60, color="C1", zorder=3, label="veri")
    axes[0].plot(grid[:, 0], model.predict(grid, n_trees=0), color="0.6", label="F0")
    axes[0].plot(grid[:, 0], model.predict(grid, n_trees=rounds), color="C3",
                 lw=2, label=f"F{rounds}")
    axes[0].set_xlabel("x")
    axes[0].set_ylabel("y")
    axes[0].set_title("Model tahmini")
    axes[0].legend()
    axes[1].plot(model.loss_history, "o-")
    axes[1].axvline(rounds, color="C3", ls="--")
    axes[1].set_xlabel("tur m")
    axes[1].set_ylabel("ortalama kayıp")
    axes[1].set_title("Kayıp her turda düşer")
    show(fig)
    talking_points(
        "Tabloyu soldan sağa oku: F0 = 7, hatalar −5, −3, 3, 5.",
        "Ağaç y'yi değil hatayı tahmin ediyor. η = 0.5: düzeltmenin yarısı eklenir.",
        "η = 1 yapınca ilk turda tahminler 3, 3, 11, 11 olur: hızlı ama sert.",
    )


def page_gradient():
    st.header("2. Hata ile gradyan aynı şey")
    st.markdown("Kayıbın tahmine göre eğimi **g**, eğriliği **h**. Kareli hatada:")
    st.latex(r"L=\tfrac12(y-\hat y)^2,\quad g=\hat y-y,\quad h=1")
    loss = loss_picker("grad")
    y_hat0 = st.slider("Mevcut tahmin ŷ (gerçek y = 0 alındı)", -4.0, 4.0, 2.0, 0.1)

    grid = np.linspace(-4.5, 4.5, 400)
    zeros = np.zeros_like(grid)
    point_y, point_pred = np.array([0.0]), np.array([y_hat0])
    g0 = loss.gradient(point_y, point_pred)[0]
    h0 = loss.hessian(point_y, point_pred)[0]
    l0 = loss.pointwise(point_y, point_pred)[0]

    fig, axes = plt.subplots(1, 2, figsize=(11, 3.8))
    axes[0].plot(grid, loss.pointwise(zeros, grid), "k", lw=2, label="kayıp L(ŷ)")
    axes[0].plot(grid, l0 + g0 * (grid - y_hat0), "C0--", label=f"teğet (eğim g = {g0:.2f})")
    axes[0].plot([y_hat0], [l0], "o", color="C3", markersize=9)
    axes[0].set_ylim(-0.5, max(4.0, 2 * l0 + 1))
    axes[0].set_xlabel("tahmin ŷ")
    axes[0].set_ylabel("kayıp")
    axes[0].legend()
    axes[1].plot(grid, loss.gradient(zeros, grid), "C0", label="g(ŷ)")
    axes[1].plot(grid, loss.hessian(zeros, grid), "C2", label="h(ŷ)")
    axes[1].axvline(y_hat0, color="C3", ls="--")
    axes[1].axhline(0, color="k", lw=0.6)
    axes[1].set_xlabel("tahmin ŷ")
    axes[1].set_ylabel("g ve h")
    axes[1].legend()
    show(fig)

    c1, c2, c3 = st.columns(3)
    c1.metric("g (eğim)", f"{g0:.3f}")
    c2.metric("−g (gitmemiz gereken yön)", f"{-g0:.3f}")
    c3.metric("h (eğrilik)", f"{h0:.3f}")
    talking_points(
        "g pozitifse tahmin fazla yüksek: ŷ'yi azalt. −g bize düzeltme yönünü verir.",
        "Kareli hatada −g = y − ŷ = artık. 'Hata tahmin etmek' ile 'gradyan inişi' aynı şey.",
        "Pseudo-Huber'de büyük hatada g sınırlanır, h sıfıra gider: aykırı değer etkisiz kalır.",
    )


def page_taylor():
    st.header("3. Taylor: kaybı parabolle yaklaşıklamak")
    st.latex(r"L(y,\hat y+f)\approx L(y,\hat y)+g\,f+\tfrac12\,h\,f^2")
    delta = st.slider("δ (Pseudo-Huber)", 0.5, 3.0, 1.0, 0.25, key="delta_taylor")
    y_hat0 = st.slider("Mevcut tahmin ŷ (gerçek y = 0)", -3.0, 3.0, 0.5, 0.1,
                       key="yhat_taylor")
    loss = PseudoHuber(delta)
    f = np.linspace(-4.0, 4.0, 400)
    exact = loss.pointwise(np.zeros_like(f), y_hat0 + f)
    p_y, p_pred = np.array([0.0]), np.array([y_hat0])
    base = loss.pointwise(p_y, p_pred)[0]
    g0 = loss.gradient(p_y, p_pred)[0]
    h0 = loss.hessian(p_y, p_pred)[0]

    fig, ax = plt.subplots(figsize=(9, 4))
    ax.plot(f, exact, "k", lw=2.2, label="gerçek kayıp")
    ax.plot(f, base + g0 * f, "C0--", label="1. derece (sadece g)")
    ax.plot(f, base + g0 * f + 0.5 * h0 * f ** 2, "C3-.", label="2. derece (g ve h)")
    ax.set_ylim(-0.5, 3.5)
    ax.set_xlabel("adım f (ağacın eklediği değer)")
    ax.set_ylabel("L(y, ŷ + f)")
    ax.legend()
    show(fig)
    st.caption(f"Bu noktada g = {g0:.3f}, h = {h0:.3f}. h küçükse parabol düzleşir ve "
               "1. dereceden farkı azalır; h büyükse eğrilik belirginleşir.")
    talking_points(
        "Sadece eğim (1. derece) bir doğru verir: nereye gideceğimizi söyler ama ne kadar "
        "gideceğimizi söylemez.",
        "Eğrilik (h) eklenince parabol çıkar: minimumu vardır, yani adım boyu belli olur.",
    )


def page_leaf():
    st.header("4. Yaprak ağırlığı: w* = −G / (H + λ)")
    st.markdown("Aynı yaprağa düşen noktaları grupla: $G=\\sum g_i$, $H=\\sum h_i$. "
                "Yaprağın amacı wᵢ'ye göre bir parabol, türevi sıfır yapınca:")
    st.latex(r"G\,w+\tfrac12 (H+\lambda)\,w^2 \;\Rightarrow\; w^*=-\frac{G}{H+\lambda}")
    X, y, g, h = first_round_gradients()
    x = X[:, 0]
    col1, col2 = st.columns(2)
    threshold = col1.slider("Bölme eşiği t (x ≤ t sol yaprak)", 0.5, 9.5, 3.0, 0.1)
    reg_lambda = col2.slider("λ", 0.0, 50.0, 0.0, 1.0)

    left = x <= threshold
    if left.all() or not left.any():
        st.warning("Bu eşikte bir yaprak boş. Eşiği değiştir.")
        return
    crit = SplitCriteria(reg_lambda, 0.0)
    w_left = crit.leaf_weight(g[left], h[left])
    w_right = crit.leaf_weight(g[~left], h[~left])
    G, H = g[left].sum(), h[left].sum()

    fig, axes = plt.subplots(1, 2, figsize=(11, 3.8))
    axes[0].scatter(x, -g, s=9, color="C0", label="−g (artık)")
    axes[0].hlines(w_left, x.min(), threshold, color="C3", lw=3, label="yaprak değeri w*")
    axes[0].hlines(w_right, threshold, x.max(), color="C3", lw=3)
    axes[0].axvline(threshold, color="0.4", ls="--")
    axes[0].set_xlabel("x")
    axes[0].set_ylabel("−g ve w*")
    axes[0].legend()
    w = np.linspace(min(0.0, w_left) - 0.6, max(0.0, w_left) + 0.6, 400)
    objective = G * w + 0.5 * (H + reg_lambda) * w ** 2
    axes[1].plot(w, objective, "C0", lw=2, label="sol yaprağın amacı")
    axes[1].plot([w_left], [G * w_left + 0.5 * (H + reg_lambda) * w_left ** 2], "o",
                 color="C3", markersize=10, label=f"w* = {w_left:.3f}")
    axes[1].set_xlabel("yaprak ağırlığı w")
    axes[1].set_ylabel("amaç")
    axes[1].legend()
    show(fig)

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("G (sol)", f"{G:.2f}")
    c2.metric("H (sol)", f"{H:.0f}")
    c3.metric("w* (sol)", f"{w_left:.3f}")
    c4.metric("w* (sağ)", f"{w_right:.3f}")
    talking_points(
        "Sağdaki parabolün en alt noktası, soldaki kırmızı çizginin yüksekliği: formül "
        "gerçekten minimumu veriyor.",
        "λ büyüdükçe w* sıfıra yaklaşır: büyük yaprak değerlerine ceza.",
    )


def page_gain():
    st.header("5. Bölme kazancı (Gain) ve γ ile budama")
    st.latex(r"\mathrm{Gain}=\tfrac12\left[\frac{G_L^2}{H_L+\lambda}+\frac{G_R^2}{H_R+\lambda}"
             r"-\frac{(G_L+G_R)^2}{H_L+H_R+\lambda}\right]-\gamma")
    X, y, g, h = first_round_gradients()
    x = X[:, 0]
    col1, col2, col3 = st.columns(3)
    reg_lambda = col1.slider("λ", 0.0, 20.0, 1.0, 0.5, key="lam_gain")
    gamma = col2.slider("γ", 0.0, 20.0, 0.0, 0.5, key="gamma_gain")
    depth = col3.slider("Ağaç derinliği", 1, 3, 2, key="depth_gain")
    post_prune = st.checkbox("γ'yı büyüdükten sonra uygula (XGBoost gibi)")

    values = np.unique(x)
    thresholds = (values[:-1] + values[1:]) / 2.0
    raw = SplitCriteria(reg_lambda, 0.0)
    gains = np.array([raw.gain(g, h, x <= t) for t in thresholds])
    best = int(np.argmax(gains))

    tree = RegressionTree(SplitCriteria(reg_lambda, gamma), max_depth=depth,
                          post_prune=post_prune).fit(X, g, h)
    grid = make_grid()

    fig, axes = plt.subplots(1, 2, figsize=(11, 3.8))
    axes[0].plot(thresholds, gains, "C0", label="ham kazanç")
    axes[0].plot(thresholds, gains - gamma, "C3", label=f"Gain (γ = {gamma:g})")
    axes[0].axhline(0, color="k", lw=0.8)
    axes[0].plot([thresholds[best]], [gains[best]], "o", color="C1", markersize=9)
    axes[0].set_xlabel("eşik t")
    axes[0].set_ylabel("kazanç")
    axes[0].legend()
    axes[1].scatter(x, -g, s=9, color="C0", label="−g")
    axes[1].plot(grid[:, 0], tree.predict(grid), "C3", lw=2.5, label="ağacın çıktısı w")
    axes[1].set_xlabel("x")
    axes[1].legend()
    show(fig)
    st.code(tree.describe(), language="text")
    verdict = "bölünür" if gains[best] - gamma > 0 else "BÖLÜNMEZ (Gain ≤ 0)"
    st.info(f"En iyi eşik t = {thresholds[best]:.2f}, ham kazanç = {gains[best]:.2f}. "
            f"γ = {gamma:g} ile kök: {verdict}.")
    talking_points(
        "Gain = bölmeli skor − bölmesiz skor − yeni yaprağın maliyeti.",
        "γ'yı artırınca kırmızı eğri aşağı kayar, sıfırın altına inen bölmeler yapılmaz.",
        "Kutuyu işaretleyince budama büyüdükten sonra yapılır: XGBoost'un yaptığı bu.",
    )


def page_boost():
    st.header("6. Canlı boosting: tüm parçalar bir arada")
    col1, col2, col3 = st.columns(3)
    loss_name = col1.radio("Kayıp", ["Kareli hata", "Pseudo-Huber"], horizontal=True,
                           key="loss_boost")
    outliers = col1.checkbox("Aykırı değer ekle")
    n = col2.slider("Ağaç sayısı M", 1, 200, 50, key="n_boost")
    eta = col2.slider("Öğrenme oranı η", 0.01, 1.0, 0.3, 0.01)
    depth = col3.slider("Derinlik", 1, 4, 2, key="depth_boost")
    lam = col3.slider("λ", 0.0, 10.0, 1.0, 0.5, key="lam_boost")
    gamma = col3.slider("γ", 0.0, 5.0, 0.0, 0.1, key="gamma_boost")

    model, X, y, outlier_idx = fit_boosting(loss_name, 1.0, n, eta, depth, lam, gamma,
                                            outliers)
    m = st.slider("Hangi turu inceleyelim (m)", 0, n, min(n, 5))
    grid = make_grid()
    staged = list(model.staged_predict(grid))
    x = X[:, 0]

    fig, axes = plt.subplots(1, 3, figsize=(16, 4))
    axes[0].scatter(x, y, s=8, color="0.6")
    if len(outlier_idx):
        axes[0].scatter(x[outlier_idx], y[outlier_idx], s=22, color="C1")
    axes[0].plot(grid[:, 0], true_function(grid[:, 0]), "k--", lw=1)
    axes[0].plot(grid[:, 0], staged[m], "C3", lw=2)
    axes[0].set_title(f"F_{m}(x)")
    axes[0].set_xlabel("x")
    axes[0].set_ylabel("y")
    axes[1].plot(model.loss_history, "C0")
    axes[1].plot([m], [model.loss_history[m]], "o", color="C3", markersize=9)
    axes[1].set_yscale("log")
    axes[1].set_title("eğitim kaybı (log)")
    axes[1].set_xlabel("tur m")
    if m >= 1:
        y_prev = model.history[m - 1]
        g = model.loss.gradient(y, y_prev)
        axes[2].scatter(x, -g, s=8, color="C0", label="−g")
        axes[2].plot(grid[:, 0], model.trees[m - 1].predict(grid), "C3", lw=2,
                     label="ağaç çıktısı w")
        axes[2].set_title(f"tur {m}: ağaç neyi öğreniyor?")
        axes[2].legend()
    else:
        axes[2].text(0.5, 0.5, "tur 0: sadece başlangıç tahmini", ha="center",
                     transform=axes[2].transAxes)
    axes[2].set_xlabel("x")
    show(fig)
    st.caption(f"M = {n}, η = {eta}: son eğitim kaybı = {model.loss_history[-1]:.4f}")
    talking_points(
        "Önce M'yi artır: model eğriye yaklaşıyor. Sonra η'yı küçült: aynı M'de daha yavaş.",
        "Aykırı değer ekleyip kayıbı Pseudo-Huber'e çevir: kareli hata aykırılara kayıyor, "
        "Pseudo-Huber dayanıyor.",
        "Derinliği artırıp M'yi büyütünce ezberlemeye başlar.",
    )


def page_xgb():
    st.header("7. Kendi kodumuz ve XGBoost")
    st.markdown("Aynı veri ve hiperparametrelerle iki model eğitilir. İlk bakışta fark çıkar; "
                "kutuyu işaretleyince XGBoost'un **üç gizli kuralı** taklit edilir.")
    col1, col2 = st.columns(2)
    n = col1.slider("Ağaç sayısı", 10, 100, 50, 10, key="n_xgb")
    eta = col1.slider("η", 0.05, 0.5, 0.3, 0.05, key="eta_xgb")
    depth = col2.slider("Derinlik", 1, 4, 3, key="depth_xgb")
    lam = col2.slider("λ", 0.0, 5.0, 1.0, 0.5, key="lam_xgb")
    gamma = col2.slider("γ", 0.0, 5.0, 1.0, 0.5, key="gamma_xgb")
    rules = st.checkbox("XGBoost kurallarını uygula (γ ölçeği, 1e-6 eşiği, sonradan budama)")

    cfg = {"eta": eta, "depth": depth, "lam": lam, "gamma": gamma, "n": n}
    X, y = wave_data()
    ours = fit_ours(X, y, cfg, xgboost_rules=rules)
    xgb = fit_xgboost(X, y, cfg)
    grid = make_grid()
    diff_train = float(np.max(np.abs(ours.predict(X) - xgb.predict(X))))

    fig, axes = plt.subplots(1, 2, figsize=(11, 3.8))
    axes[0].scatter(X[:, 0], y, s=8, color="0.6")
    axes[0].plot(grid[:, 0], ours.predict(grid), "C3", lw=2.2, label="kendi kodumuz")
    axes[0].plot(grid[:, 0], xgb.predict(grid), "k--", lw=1.2, label="XGBoost")
    axes[0].set_xlabel("x")
    axes[0].set_ylabel("y")
    axes[0].legend()
    axes[1].semilogy(grid[:, 0], np.abs(ours.predict(grid) - xgb.predict(grid)) + 1e-12)
    axes[1].set_xlabel("x")
    axes[1].set_ylabel("|fark|")
    axes[1].set_title("mutlak tahmin farkı (log)")
    show(fig)
    st.metric("En büyük mutlak fark (eğitim noktalarında)", f"{diff_train:.2e}")
    if rules or (gamma == 0.0 and lam == 0.0):
        st.success("Fark float32 yuvarlama düzeyinde: kodumuz XGBoost'u yeniden üretiyor.")
    else:
        st.warning("Fark büyük: kütüphanenin gizli kuralları devrede. Kutuyu işaretle.")
    talking_points(
        "Önce kutu kapalıyken fark 10⁻² ile 10⁻¹ düzeyinde. Aynı formül, farklı sonuç.",
        "Üç gizli kural: (1) kazanç ½ çarpanı olmadan hesaplanıyor, (2) çok küçük kazançlı "
        "bölmeler yapılmıyor, (3) γ ağaç büyüdükten sonra budama olarak uygulanıyor.",
        "Bu kuralları kaynak koddan değil, deneyle çıkardım.",
    )


PAGES = {
    "0. Problem": page_intro,
    "1. Sezgi: hatayı tahmin eden ağaçlar": page_intuition,
    "2. Hata = gradyan": page_gradient,
    "3. Taylor açılımı": page_taylor,
    "4. Yaprak ağırlığı w*": page_leaf,
    "5. Bölme kazancı ve γ": page_gain,
    "6. Canlı boosting": page_boost,
    "7. XGBoost karşılaştırması": page_xgb,
}


def main():
    st.set_page_config(page_title="GBDT ve XGBoost", layout="wide")
    st.sidebar.title("GBDT ve XGBoost")
    st.sidebar.caption("ISE 521 · Konu 04")
    choice = st.sidebar.radio("Adım", list(PAGES))
    PAGES[choice]()


main()
