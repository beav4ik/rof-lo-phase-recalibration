# -*- coding: utf-8 -*-
"""
Модель для анализа чувствительности.

Физика и формулы (1)-(10) не менялись: dG_samples наследуется из fast_mc.Ensemble (эквивалент pipeline.py,
проверен на исходной реализации). Добавлено только:
  1. FastEnsemble - векторизованная генерация ансамбля (батч-Холецкий) с общими случайными числами:
     при одном зерне матрицы u, theta, w генерируются один раз на N_MAX=32 узлов, а ансамбль для меньшего N
     и любых R, L_corr, k_route берётся из них. Функция «параметры -> интервал» становится гладкой и
     детерминированной (для индексов Соболя это нужно: шум Монте-Карло не маскирует изменение параметров).
  2. critical_dT - решение mean dG(dT) = порог по логарифмической шкале (секущие + brentq) вместо
     25 шагов бисекции: тот же корень с точностью ~1e-9, но в 3-4 раза меньше вызовов dG_samples.
  3. interval_s = dT*/v - ЗАКОН 1/v. Потери зависят только от dT_scale = v*t (формулы (1)-(10)), поэтому
     критическое dT* считается один раз, а интервал при любом темпе v получается делением.
"""
import numpy as np
from scipy.optimize import brentq
from fast_mc import Ensemble, RATE_ETSI

ALPHA_SMF = 39.0     # пс/км/К, [21] статьи
ALPHA_TS = 3.7       # пс/км/К, термостабилизированное волокно
N_MAX = 32
BASE = dict(N=8, R_km=5.0, L_corr_km=0.5, k_route=1.4, f_ghz=136.0, osc="photonic")


class FastEnsemble(Ensemble):
    """Ансамбль из n реализаций (геометрия + единичное коррелированное поле), векторно, общие числа по зерну."""

    def __init__(self, N, R_km, L_corr_km, n_trials, seed, k_route=1.4):
        rng = np.random.default_rng(seed)
        u = rng.random((n_trials, N_MAX))
        th = rng.random((n_trials, N_MAX)) * (2 * np.pi)
        w = rng.standard_normal((n_trials, N_MAX))
        self.N, self.n = N, n_trials
        r = R_km * np.sqrt(u[:, :N])
        x, y = r * np.cos(th[:, :N]), r * np.sin(th[:, :N])
        self.L = k_route * r                                                  # формула (5)
        dist = np.hypot(x[:, :, None] - x[:, None, :], y[:, :, None] - y[:, None, :])
        cov = np.eye(N) if L_corr_km <= 0 else np.exp(-dist / L_corr_km)      # формула (6)
        cov = cov + 1e-9 * np.eye(N)
        chol = np.linalg.cholesky(cov)
        self.z = np.einsum("nij,nj->ni", chol, w[:, :N])
        self.iu, self.ju = np.triu_indices(N, k=1)


def mean_dG(E, dT_scale, alpha, f_hz, osc):
    return float(np.mean(E.dG_samples(dT_scale, alpha=alpha, f_hz=f_hz, osc=osc)))


def _step(g, slope):
    """Шаг по ln(dT) к корню: -g/slope, не меньше 0,02 по модулю (чтобы гарантированно перешагнуть корень)."""
    st = -g / slope
    return float(np.sign(st) * np.clip(abs(st), 0.02, 2.0)) if g != 0 else 0.02


def critical_dT(E, threshold_db, alpha, f_hz, osc, dT0=None, return_calls=False):
    """dT* (°C): единственное значение dT_scale = v*t, при котором средняя по ансамблю потеря равна порогу."""
    calls = [0]
    def G(lx):
        calls[0] += 1
        return np.log(mean_dG(E, np.exp(lx), alpha, f_hz, osc)) - np.log(threshold_db)
    lx = np.log(dT0 if dT0 else 6e-3 * 39.0 / alpha)
    g = G(lx)
    lx2 = lx + _step(g, 2.0)                             # малый сигнал: dG ~ dT^2, наклон 2 в логарифмах
    g2 = G(lx2)
    guard = 0
    while np.sign(g) == np.sign(g2) and guard < 40:
        s = (g2 - g) / (lx2 - lx) if lx2 != lx else 2.0
        s = float(np.clip(s, 0.5, 4.0))
        lx, g = lx2, g2
        lx2 = lx + _step(g, s)
        g2 = G(lx2); guard += 1
    if np.sign(g) == np.sign(g2):
        raise RuntimeError("порог не достигнут / нет смены знака")
    root = brentq(G, min(lx, lx2), max(lx, lx2), xtol=1e-10, rtol=1e-12, maxiter=100)
    out = float(np.exp(root))
    return (out, calls[0]) if return_calls else out


def interval_s(params, threshold_db=1.0, alpha=ALPHA_SMF, rate=RATE_ETSI, n=1000, seed=1):
    """Интервал перекалибровки (с) для набора параметров; rate - темп °C/с (по умолчанию ETSI 0,5 °C/мин)."""
    p = dict(BASE); p.update(params)
    E = FastEnsemble(int(p["N"]), p["R_km"], p["L_corr_km"], n, seed, p["k_route"])
    dT = critical_dT(E, threshold_db, alpha, p["f_ghz"] * 1e9, p["osc"])
    return dT / rate


# ---------- глобальный анализ: отображение единичного куба на факторы ----------
# Распределения входов (задаются здесь):
#   k_route  ~ равномерное 1,3..1,5               (диапазон из статьи, 4.2)
#   L_corr   ~ логарифмически-равномерное 0,1..2 км (100 м ... 2 км, 5.2)
#   N        ~ равновероятно {4, 8, 16, 32}       (значения, рассмотренные в статье, 5.1)
#   R        ~ логарифмически-равномерное 1..45 км (границы диапазона статьи, 5.1)
#   f        ~ равномерное 126,5..145,5 ГГц
#   osc      ~ равновероятно {electronic, photonic}
#   seed     ~ равновероятное целое 1..10000 - «фиктивный» фактор: зерно Монте-Карло (оценка шума метода)
FACTORS_FULL = ["k_route", "L_corr_km", "N", "R_km", "f_ghz", "osc", "mc_seed"]
FACTORS_COND = ["k_route", "L_corr_km", "f_ghz", "osc", "mc_seed"]      # N=8 и R=5 км зафиксированы


def params_from_unit(u, factors):
    p, seed = {}, 1
    for name, x in zip(factors, u):
        x = min(max(float(x), 0.0), 1.0 - 1e-12)
        if name == "k_route": p[name] = 1.3 + 0.2 * x
        elif name == "L_corr_km": p[name] = 0.1 * 20.0 ** x
        elif name == "N": p[name] = 4 * 2 ** int(x * 4)
        elif name == "R_km": p[name] = 45.0 ** x
        elif name == "f_ghz": p[name] = 126.5 + 19.0 * x
        elif name == "osc": p[name] = "electronic" if x < 0.5 else "photonic"
        elif name == "mc_seed": seed = 1 + int(x * 10000)
        else: raise KeyError(name)
    return p, seed


def log_interval_from_unit(u, factors, n=500):
    p, seed = params_from_unit(u, factors)
    return float(np.log(interval_s(p, n=n, seed=seed)))
