# -*- coding: utf-8 -*-
"""Аналитические эластичности σ* по f_c и k из (13) статьи, их численная проверка, диапазоны для анализа Соболя.
Формула: σ* = β(N, κ) / (2π f_c α k R), κ = R/ℓ; β не зависит от f_c, α, k (точечная модель, равные амплитуды, δ = 0).
Аналитика: ∂lnσ*/∂ln f_c = ∂lnσ*/∂ln α = ∂lnσ*/∂ln k = −1; ∂lnσ*/∂ln R = −1 + ε_κ; ∂lnσ*/∂ln ℓ = −ε_κ, ε_κ = ∂lnβ/∂lnκ
(неявная функция: ε_κ = −(1/2)(∂E/∂lnκ)/(∂E/∂lnA) при A = A*, E = 1/N + (N−1)/N · J(A, κ)).
Проверки: (а) конечные разности по quad (R, ℓ, k, G0, N); (б) конечные разности по полной модели Монте-Карло (ансамбль, фазы по f и α);
(в) интегральная модель B, где k масштабирует и длины, и расстояния; (г) индексы Соболя усечённой модели (N = 8, равные амплитуды) для диапазонов статьи и других.
Время несколько минут; зерно 7 (МК), 5 (Соболь). Результат: elasticities.json."""
import _bootstrap  # noqa: F401
import sys, types, math, json, os, time
import numpy as np
from core_integral import *
import quad
from core import ensemble, phases, eta_inst, sigma_star, F0, ALPHA_SMF
from cluster import cluster_ens, cluster_sigma_star

OUT = "elasticities.json"
res = json.load(open(os.path.join(HERE, OUT), encoding="utf-8")) if os.path.exists(os.path.join(HERE, OUT)) else {}
def save(): dump(res, OUT)
t0 = time.time()
NQ = 64
N0, G00, K0 = 8, 1.0, 1.4

res["conditions"] = dict(
    base="N = 8, G0 = 1 дБ, f_c = 136 ГГц, α = 39 пс/(км·К), k = 1,4; кластер R = 100 м, ℓ = 500 м (κ = 0,2); одноярусная R = 5 км, ℓ = 500 м (κ = 10)",
    quad=f"quad, Гаусс–Лежандр {NQ}³", fd="центральные разности по ln x, шаг ±5 % (h = 0,05), для проверки эластичности ±1 % тоже",
    mc="n = 20000 раскладок, зерно 7, одна и та же последовательность случайных чисел при всех значениях параметра; критерий – средняя мощность",
    sobol="усечённая модель ln τ* = ln β(8, R/ℓ) − ln(2π f α k R) + const, Saltelli/Jansen, 2^17 базовых точек, зерно 5; β – сплайн по ln κ (120 узлов)",
    sobol_ranges="R логарифмически-равномерно 50–200 м, ℓ логарифмически-равномерно 100–2000 м, f_c равномерно 126,5–145,5 ГГц, k равномерно 1,3–1,5 (как в статье)")
save()

# ---------------------------------------------------------------- 1. аналитика
def E_of(lnA, kappa, N=N0): return 1.0 / N + (N - 1.0) / N * quad.J(math.exp(lnA), kappa, NQ)
def eps_kappa(kappa, N=N0, G0=G00):
    """ε_κ = dlnβ/dlnκ по неявной функции"""
    A = quad.A_star(N, kappa, G0, NQ)
    h = 1e-3
    dEdlnA = (E_of(math.log(A) + h, kappa, N) - E_of(math.log(A) - h, kappa, N)) / (2 * h)
    dEdlnk = (E_of(math.log(A), kappa * math.exp(h), N) - E_of(math.log(A), kappa * math.exp(-h), N)) / (2 * h)
    return -0.5 * dEdlnk / dEdlnA, math.sqrt(2 * A)
if "eps_kappa_table" not in res:
    tab = {}
    for kap in (0.01, 0.025, 0.05, 0.1, 0.2, 0.5, 1.0, 2.0, 5.0, 10.0, 25.0, 50.0, 100.0):
        e, b = eps_kappa(kap)
        h = 0.01
        fd = (math.log(quad.beta(N0, kap * math.exp(h), G00, NQ)) - math.log(quad.beta(N0, kap * math.exp(-h), G00, NQ))) / (2 * h)
        tab[f"{kap:g}"] = dict(beta=b, eps_kappa_implicit=e, eps_kappa_fd=fd, el_R=-1 + e, el_ell=-e, el_f=-1.0, el_k=-1.0)
    res["eps_kappa_table"] = tab; save()
    print("ε_κ: %.0f с" % (time.time() - t0))

# ---------------------------------------------------------------- 2. численная проверка: quad
def sig_q(R, ell, N=N0, k=K0, G0=G00):
    return sigma_star_point_quad14(R, ell, N, k, G0, NQ)
def fd_el(fun, x0, h=0.05):
    return (math.log(fun(x0 * math.exp(h))) - math.log(fun(x0 * math.exp(-h)))) / (2 * h)
if "fd_quad14" not in res:
    out = {}
    for nm, (R, ell) in {"кластер R=100 м": (0.1, 0.5), "одноярусная R=5 км": (5.0, 0.5)}.items():
        kap = R / ell; e, _ = eps_kappa(kap); r = {}
        for h in (0.05, 0.01):
            r[f"h={h}"] = dict(R=fd_el(lambda x: sig_q(x, ell), R, h), ell=fd_el(lambda x: sig_q(R, x), ell, h), k=fd_el(lambda x: sig_q(R, ell, k=x), K0, h),
                               G0=fd_el(lambda x: sig_q(R, ell, G0=x), G00, h), N=fd_el(lambda x: sig_q(R, ell, N=x), N0, h))
        r["analytic"] = dict(R=-1 + e, ell=-e, k=-1.0, f=-1.0, alpha=-1.0, eps_kappa=e, kappa=kap)
        out[nm] = r
    res["fd_quad14"] = out; save(); print("FD quad: %.0f с" % (time.time() - t0))

# ---------------------------------------------------------------- 3. численная проверка: полная модель Монте-Карло
if "fd_mc" not in res:
    out = {}
    h = 0.05
    n = 20000
    def mc_one(Rk, ell, k, f, alpha):
        L, z = ensemble(N0, Rk, ell, n, 7, k)
        return sigma_star(L, z, "power", 1.0, f=f, alpha=alpha, N=N0)
    def mc_cl(Rk, ell, k, f, alpha):
        E = cluster_ens(N0, Rk, ell, n, 7, k)
        return cluster_sigma_star(E, "power", 1.0, True, f=f, alpha=alpha)
    for nm, fn, R in (("одноярусная R=5 км, равные", mc_one, 5.0), ("кластер R=100 м, веса", mc_cl, 0.1)):
        b = dict(Rk=R, ell=0.5, k=K0, f=F0, alpha=ALPHA_SMF)
        def el(key):
            def g(x):
                a = dict(b); a[key] = x; return fn(a["Rk"], a["ell"], a["k"], a["f"], a["alpha"])
            return fd_el(g, b[key], h)
        out[nm] = dict(f=el("f"), alpha=el("alpha"), k=el("k"), R=el("Rk"), ell=el("ell"), sigma_star_mK=fn(R, 0.5, K0, F0, ALPHA_SMF) * 1e3)
    res["fd_mc"] = out; save(); print("FD MC: %.0f с" % (time.time() - t0))

# ---------------------------------------------------------------- 4. интегральная модель «B»
if "fd_integral_B" not in res:
    out = {}
    for nm, R in (("кластер R=100 м", 0.1), ("одноярусная R=5 км", 5.0)):
        def sq(Rk=R, ell=0.5, k=K0): return PairQuad(Rk, ell, k, "B", 20, 20).sigma_star(N0, G00, "Q")
        h = 0.05
        out[nm] = dict(sigma_star_mK=sq() * 1e3, R=fd_el(lambda x: sq(Rk=x), R, h), ell=fd_el(lambda x: sq(ell=x), 0.5, h), k=fd_el(lambda x: sq(k=x), K0, h),
                       f="−1 (c_φ ∝ f)", asympt="−1/2, −1/2, −1/2 при ℓ << L (σ* ∝ (ℓkR)^(−1/2))")
    res["fd_integral_B"] = out; save(); print("FD интегр.: %.0f с" % (time.time() - t0))

# ---------------------------------------------------------------- 5. усечённый Соболь
if "lnbeta_spline" not in res:
    lk = np.linspace(math.log(0.002), math.log(2000.0), 120)
    lb = np.array([math.log(quad.beta(N0, math.exp(x), G00, 40)) for x in lk])
    res["lnbeta_spline"] = dict(lnkappa=lk.tolist(), lnbeta=lb.tolist())
    # точность узлов: квадратура 40 против 64 в 3 точках
    res["lnbeta_spline"]["check_n40_vs_n64"] = [math.log(quad.beta(N0, kk, G00, 64)) - float(np.interp(math.log(kk), lk, lb)) for kk in (0.05, 0.3, 3.0)]
    save(); print("spline: %.0f с" % (time.time() - t0))
LK = np.array(res["lnbeta_spline"]["lnkappa"]); LB = np.array(res["lnbeta_spline"]["lnbeta"])
from scipy.interpolate import CubicSpline
CS = CubicSpline(LK, LB)

def model(X, rng_):
    """X: (n,4) в порядке R_km, ell_km, f_Hz, k  -> ln tau* (до константы)"""
    R, ell, f, k = X.T
    return CS(np.log(R / ell)) - np.log(2 * np.pi * f * ALPHA_SMF * 1e-12 * k * R)

def sample(U, spec):
    (R1, R2), (l1, l2), (f1, f2), (k1, k2) = spec
    return np.column_stack([R1 * (R2 / R1) ** U[:, 0], l1 * (l2 / l1) ** U[:, 1], f1 + (f2 - f1) * U[:, 2], k1 + (k2 - k1) * U[:, 3]])

def sobol(spec, m=17, seed=5):
    rng = np.random.default_rng(seed); n = 2 ** m
    A = rng.random((n, 4)); B = rng.random((n, 4))
    fA = model(sample(A, spec), None); fB = model(sample(B, spec), None)
    var = np.var(np.concatenate([fA, fB]), ddof=1); f0 = np.mean(np.concatenate([fA, fB]))
    S1, ST = [], []
    for i in range(4):
        ABi = A.copy(); ABi[:, i] = B[:, i]
        fAB = model(sample(ABi, spec), None)
        S1.append(float(np.mean(fB * (fAB - fA)) / var)); ST.append(float(0.5 * np.mean((fA - fAB) ** 2) / var))
    return dict(var_ln_tau=float(var), S1=dict(zip(("R", "ell", "f", "k"), S1)), ST=dict(zip(("R", "ell", "f", "k"), ST)), sum_S1=float(sum(S1)))
SOB = dict(R=(0.05, 0.2), ell=(0.1, 2.0), f=(126.5e9, 145.5e9), k=(1.3, 1.5))
SPEC0 = (SOB["R"], SOB["ell"], SOB["f"], SOB["k"])
def lin_share(spec):
    """аналитическая оценка доли дисперсии f и k: Var(ln x)/Var(ln τ*)"""
    return None

if "sobol" not in res:
    r = {}
    r["базовые диапазоны статьи"] = sobol(SPEC0)
    r["базовые, 2^15 (оценка шума)"] = sobol(SPEC0, 15, 6)
    v = r["базовые диапазоны статьи"]["var_ln_tau"]
    rng = np.random.default_rng(1)
    vf = float(np.var(np.log(126.5 + 19 * rng.random(10 ** 6)))); vk = float(np.var(np.log(1.3 + 0.2 * rng.random(10 ** 6))))
    r["аналитическая доля f и k (Var ln x / Var ln τ*)"] = dict(f=vf / v, k=vk / v, var_ln_f=vf, var_ln_k=vk)
    # полный Соболь статьи (sobol_power_m13_n500.json) для сравнения
    j = json.load(open(str(find_result("sobol_power_m13_n500.json")), encoding="utf-8"))
    r["полный Соболь статьи, 2^13 (S1: Rk, N, k, Lc, f, h, gamma, w, seed)"] = dict(zip(j["factors"], j["S1"])) | dict(var_ln_tau=j["var_ln_tau"])
    # варианты диапазонов (по одному изменению)
    var = {}
    def add(name, **kw):
        s = dict(SOB); s.update(kw); var[name] = sobol((s["R"], s["ell"], s["f"], s["k"]), 16, 7)
    add("R 1–50 км (одноярусная)", R=(1.0, 50.0))
    add("R 500–2000 м", R=(0.5, 2.0))
    add("R 80–125 м (узкий)", R=(0.08, 0.125))
    add("R 90–110 м (очень узкий)", R=(0.09, 0.11))
    add("ℓ 300–700 м (узкий)", ell=(0.3, 0.7))
    add("ℓ 100–200 м", ell=(0.1, 0.2))
    add("ℓ 1000–5000 м", ell=(1.0, 5.0))
    add("f_c 100–300 ГГц", f=(100e9, 300e9))
    add("k 1,0–2,0", k=(1.0, 2.0))
    add("R 80–125 м, ℓ 300–700 м", R=(0.08, 0.125), ell=(0.3, 0.7))
    add("R 90–110 м, ℓ 400–600 м", R=(0.09, 0.11), ell=(0.4, 0.6))
    r["варианты"] = var
    # порог: ширина диапазона R (отношение верхней границы к нижней, середина 100 м по логарифму), при которой доля f+k достигает 5, 10 и 25 %
    scan = {}
    for rho in (1.05, 1.1, 1.2, 1.3, 1.5, 2.0, 3.0, 4.0, 8.0):
        a, b = 0.1 / math.sqrt(rho), 0.1 * math.sqrt(rho)
        s = sobol((  (a, b), SOB["ell"], SOB["f"], SOB["k"]), 15, 8)
        scan[f"R: отношение границ {rho}"] = dict(S1_f_plus_k=s["S1"]["f"] + s["S1"]["k"], S1_R=s["S1"]["R"], S1_ell=s["S1"]["ell"], S1_R_plus_ell=s["S1"]["R"] + s["S1"]["ell"], var=s["var_ln_tau"])
    r["сканирование ширины R (середина 100 м, ℓ 100–2000 м)"] = scan
    scan2 = {}
    for rho in (1.05, 1.1, 1.2, 1.5, 2.0, 5.0, 20.0):
        a, b = 0.5 / math.sqrt(rho), 0.5 * math.sqrt(rho)
        s = sobol((SOB["R"], (a, b), SOB["f"], SOB["k"]), 15, 9)
        scan2[f"ℓ: отношение границ {rho}"] = dict(S1_f_plus_k=s["S1"]["f"] + s["S1"]["k"], S1_R=s["S1"]["R"], S1_ell=s["S1"]["ell"], S1_R_plus_ell=s["S1"]["R"] + s["S1"]["ell"], var=s["var_ln_tau"])
    r["сканирование ширины ℓ (середина 500 м, R 50–200 м)"] = scan2
    res["sobol"] = r
    res["not_in_sobol"] = dict(
        paper_text="δL0 (δ, L0), постоянная времени кабеля, параметры грунта, G0 (описание анализа чувствительности в статье)",
        fixed_in_sobol="темп v = 0,5 °C/мин (ETSI), тип волокна α = 39 пс/(км·К) (SMF-28), порог G0 = 1 дБ, критерий – средняя мощность, источник – фотонный, закон σ_T = vτ/2, одноярусный вариант (R = 5 км) не варьировался, модель трасс – точечная (4), (9)")
    res["time_s"] = time.time() - t0
    save()
    base = r["базовые диапазоны статьи"]
    print("DONE %.0f с" % (time.time() - t0))

# ---------------------------------------------------------------- 6. расширенный Соболь: G0 и δL0 (индикативно, равные амплитуды, формула β(N, κ, ε) по (13) статьи)
if "sobol_ext" not in res:
    from scipy.interpolate import RegularGridInterpolator
    lk = np.linspace(math.log(0.02), math.log(3.0), 20); lg = np.linspace(math.log(0.5), math.log(3.0), 6); le = np.linspace(math.log(1e-3), math.log(30.0), 24)
    G = np.zeros((len(lk), len(lg), len(le)))
    for i, a in enumerate(lk):
        for j, b in enumerate(lg):
            for l, c in enumerate(le):
                G[i, j, l] = math.log(beta_point(N0, math.exp(a), math.exp(c), math.exp(b), 40))
    RGI = RegularGridInterpolator((lk, lg, le), G, method="cubic")
    ext = {}
    def sob_gen(fun, d, names, m=15, seed=11):
        rng = np.random.default_rng(seed); n = 2 ** m
        A = rng.random((n, d)); B = rng.random((n, d))
        fA, fB = fun(A), fun(B); var = np.var(np.concatenate([fA, fB]), ddof=1)
        S1, ST = [], []
        for i in range(d):
            AB = A.copy(); AB[:, i] = B[:, i]; fAB = fun(AB)
            S1.append(float(np.mean(fB * (fAB - fA)) / var)); ST.append(float(0.5 * np.mean((fA - fAB) ** 2) / var))
        return dict(var_ln_tau=float(var), S1=dict(zip(names, S1)), ST=dict(zip(names, ST)), sum_S1=float(sum(S1)))
    def mk(use_G0, use_delta):
        def fun(U):
            R = 0.05 * 4 ** U[:, 0]; ell = 0.1 * 20 ** U[:, 1]; f = 126.5e9 + 19e9 * U[:, 2]; k = 1.3 + 0.2 * U[:, 3]
            col = 4
            G0 = np.full(len(U), 1.0)
            if use_G0: G0 = 0.5 * 6 ** U[:, col]; col += 1
            eps = np.full(len(U), 1e-3)
            if use_delta:
                dl = 0.05 * U[:, col]; L0 = 1.0 * 20 ** U[:, col + 1]
                eps = np.maximum(dl * L0 / (k * R), 1e-3)
            P = np.column_stack([np.log(R / ell), np.log(G0), np.log(np.minimum(eps, 30.0))])
            return RGI(P) - np.log(2 * np.pi * f * ALPHA_SMF * 1e-12 * k * R)
        return fun
    ext["+ G0 0,5–3 дБ (логарифмически-равномерно)"] = sob_gen(mk(True, False), 5, ("R", "ell", "f", "k", "G0"))
    ext["+ G0 и δ 0–5 % × L0 1–20 км (δL0/(kR) до 7; равные амплитуды)"] = sob_gen(mk(True, True), 7, ("R", "ell", "f", "k", "G0", "delta", "L0"))
    ext["+ δ 0–5 % × L0 1–20 км при G0 = 1 дБ"] = sob_gen(mk(False, True), 6, ("R", "ell", "f", "k", "delta", "L0"))
    res["sobol_ext"] = ext
    # σ* при крайних G0 (точечная модель, кластер κ = 0,2)
    res["G0_sweep_kappa0.2"] = {f"{g}": quad.beta(N0, 0.2, g, NQ) for g in (0.5, 1.0, 2.0, 3.0)}
    res["time_s"] = time.time() - t0
    save()
    print("EXT DONE %.0f с" % (time.time() - t0))
