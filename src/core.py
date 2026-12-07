# -*- coding: utf-8 -*-
"""
core.py – общие функции расчётов.
Модель статьи не менялась: фазы phi_i = 2*pi*f*alpha*L_i*dT_i, dT_i ~ N(0, sigma_T^2) с корреляцией exp(-r/L_corr),
L_i = k_route * r_i. Здесь мгновенная мощность одной реализации (без шума источника):
    eta = |sum_i a_i exp(j phi_i)|^2 / (sum_i a_i)^2,  потеря = -10 lg eta.
"""
import math, json, os
import numpy as np
from scipy.optimize import brentq
from paths import OUT
V_ETSI = 0.5 / 60.0          # К/с
ALPHA_SMF, ALPHA_TS = 39.0, 3.7   # пс/км/К
F0 = 136e9


def phases(L_km, z, sigT, f=F0, alpha=ALPHA_SMF):
    """phi_i, рад; L_km (n,N), z (n,N) – единичное коррелированное поле, sigT – К."""
    return 2 * np.pi * f * alpha * 1e-12 * L_km * z * sigT


def eta_inst(phi, a=None):
    if a is None:
        s = np.exp(1j * phi).sum(axis=1)
        return (s.real ** 2 + s.imag ** 2) / phi.shape[1] ** 2
    s = (a * np.exp(1j * phi)).sum(axis=1)
    return (s.real ** 2 + s.imag ** 2) / a.sum(axis=1) ** 2


def loss_stat(eta, crit, N=None):
    """crit: 'power' = -10lg E[eta]; 'meandB' = E[-10lg eta]; 'meandB_floor' (как в fast_mc: eta >= 1/N);
    'p95' / 'p05' / 'p50' – процентили мгновенной потери."""
    if crit == "power":
        return -10 * math.log10(eta.mean())
    if crit == "meandB":
        return float(np.mean(-10 * np.log10(np.maximum(eta, 1e-300))))
    if crit == "meandB_floor":
        return float(np.mean(-10 * np.log10(np.maximum(eta, 1.0 / N))))
    q = {"p95": 95, "p05": 5, "p50": 50, "p99": 99}[crit]
    return float(np.percentile(-10 * np.log10(np.maximum(eta, 1e-300)), q))


def sigma_star(L, z, crit, thr_db, f=F0, alpha=ALPHA_SMF, a=None, N=None, lo=1e-6, hi=1.0):
    """критическое sigma_T (К): loss_stat(sigma*) = thr. Статистика монотонна по sigma_T."""
    N = L.shape[1] if N is None else N
    g = lambda ls: loss_stat(eta_inst(phases(L, z, math.exp(ls), f, alpha), a), crit, N) - thr_db
    return math.exp(brentq(g, math.log(lo), math.log(hi), xtol=1e-12, rtol=1e-12, maxiter=200))


def tau_etsi(sig_star, v=V_ETSI):
    """tau* = 2 sigma*/v для sigma_T = v t / 2"""
    return 2 * sig_star / v


def ensemble(N, R_km, Lc_km, n, seed, k=1.4):
    from sensitivity_model import FastEnsemble
    E = FastEnsemble(N, R_km, Lc_km, n, seed, k)
    return E.L, E.z


def dump(obj, name):
    p = os.path.join(OUT, name)
    with open(p, "w", encoding="utf-8") as fh:
        json.dump(obj, fh, indent=1, ensure_ascii=False, default=float)
    return p
