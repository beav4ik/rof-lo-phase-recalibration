# -*- coding: utf-8 -*-
"""Квадратура E[eta] = 1/N + (N-1)/N * J(A, kappa) (одноярусная схема, равные амплитуды).
J = 8/pi * int_0^1 dt t int_0^pi dtheta int_0^1 ds s^3 exp(-A(1+t^2)s^2) exp(2 A t s^2 exp(-kappa d s)),
d = sqrt(1+t^2-2t cos theta);  A = (2 pi f_c alpha k R sigma_T)^2 / 2;  kappa = R/L_corr."""
import numpy as np
from scipy.optimize import brentq

_cache = {}


def _nodes(n):
    if n not in _cache:
        x, w = np.polynomial.legendre.leggauss(n)
        _cache[n] = (0.5 * (x + 1), 0.5 * w)          # на [0,1]
    return _cache[n]


def _grid(n):
    x, w = _nodes(n)
    s, t = np.meshgrid(x, x, indexing="ij")
    th = np.pi * x
    wth = np.pi * w
    # d[t, theta]
    d = np.sqrt(np.maximum(1 + x[:, None] ** 2 - 2 * x[:, None] * np.cos(th)[None, :], 0.0))
    return x, w, th, wth, d


def J(A, kappa, n=96, kind="exp"):
    """kind='exp' -> E[exp(-sigma12^2/2)];  kind='u1u2' -> E[u1 u2 exp(-kappa q)] (для g(kappa))"""
    x, w, th, wth, d = _grid(n)
    # индексы: t (n), theta (n), s (n)
    t = x[:, None, None]
    s = x[None, None, :]
    dd = d[:, :, None]
    if kind == "exp":
        f = s ** 3 * np.exp(-A * (1 + t ** 2) * s ** 2 + 2 * A * t * s ** 2 * np.exp(-kappa * dd * s))
    else:
        f = s ** 3 * (s ** 2 * t) * np.exp(-kappa * dd * s)
    W = w[:, None, None] * wth[None, :, None] * w[None, None, :]
    return 8 / np.pi * float(np.sum(t * f * W))


def J_kappa_inf(A):
    return ((1 - np.exp(-A)) / A) ** 2 if A > 1e-8 else 1.0 - A


def J_kappa_0(A, n=400):
    """полная корреляция температур: E exp(-A (u1-u2)^2), u1,u2 с плотностью 2u"""
    x, w = _nodes(n)
    u1, u2 = np.meshgrid(x, x, indexing="ij")
    return float(np.sum(4 * u1 * u2 * np.exp(-A * (u1 - u2) ** 2) * w[:, None] * w[None, :]))


def Eeta(N, A, kappa, n=96):
    return 1.0 / N + (N - 1) / N * J(A, kappa, n)


def A_from_sigma(sigT, R_km, f=136e9, alpha_ps_km=39.0, k=1.4):
    return 0.5 * (2 * np.pi * f * alpha_ps_km * 1e-12 * k * R_km * sigT) ** 2


def A_star(N, kappa, thr_db=1.0, n=64, Jfun=None):
    target = 10 ** (-thr_db / 10)
    Jf = Jfun if Jfun else (lambda A: J(A, kappa, n))
    g = lambda lnA: 1.0 / N + (N - 1) / N * Jf(np.exp(lnA)) - target
    return float(np.exp(brentq(g, np.log(1e-6), np.log(1e3), xtol=1e-10)))


def beta(N, kappa, thr_db=1.0, n=64):
    """beta = 2 pi f_c alpha k R sigma* = sqrt(2 A*)   (критерий: средняя мощность)"""
    return float(np.sqrt(2 * A_star(N, kappa, thr_db, n)))
