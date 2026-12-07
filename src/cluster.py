# -*- coding: utf-8 -*-
"""Двухъярусная кластерная схема : центральный блок --(магистраль L0)--> узел кластера (развилка) --(ветви L_i = k r_i)--> N узлов
в круге радиуса Rk вокруг развилки; абонент в случайной точке круга; амплитуды по бюджету радиолинии.
Фаза узла: phi_i = 2 pi f alpha [ L0 (dT0 + delta*eps_i) + L_i dT_i ];  dT0 – общий дрейф магистрали (на сложение не влияет),
delta*eps_i – независимая доля дрейфа магистрального волокна (отдельные волокна одного кабеля), delta=0 – одно общее волокно."""
import numpy as np, math
from core import *

H_REL_M = 8.5          # допущение авторов: узел на опоре 10 м, антенна абонента 1,5 м
GAMMA_DB_KM = 1.0      # допущение: поглощение в атмосфере на 136 ГГц порядка 1 дБ/км (P.676); влияние на 0,3 км < 0,3 дБ


def cluster_ens(N, Rk_km, Lc_km, n, seed, k=1.4, h_m=H_REL_M, gamma=GAMMA_DB_KM):
    rng = np.random.default_rng(seed)
    u = rng.random((n, N)); th = rng.random((n, N)) * 2 * np.pi
    r = Rk_km * np.sqrt(u)
    x, y = r * np.cos(th), r * np.sin(th)
    ru = Rk_km * np.sqrt(rng.random(n)); tu = rng.random(n) * 2 * np.pi
    sx, sy = ru * np.cos(tu), ru * np.sin(tu)
    dist = np.hypot(x[:, :, None] - x[:, None, :], y[:, :, None] - y[:, None, :])
    cov = np.eye(N) if Lc_km <= 0 else np.exp(-dist / Lc_km)
    chol = np.linalg.cholesky(cov + 1e-9 * np.eye(N))
    z = np.einsum("nij,nj->ni", chol, rng.standard_normal((n, N)))
    eps = rng.standard_normal((n, N))
    z0 = rng.standard_normal((n, 1))
    d_km = np.sqrt((x - sx[:, None]) ** 2 + (y - sy[:, None]) ** 2 + (h_m / 1000.0) ** 2)
    a = (1.0 / d_km) * 10 ** (-gamma * d_km / 20.0)           # амплитуда: свободное пространство + поглощение
    return dict(L=k * r, z=z, eps=eps, z0=z0, a=a, d_km=d_km, N=N)


def cluster_phases(E, sigT, f=F0, alpha=ALPHA_SMF, L0_km=0.0, delta=0.0, common=True):
    c = 2 * np.pi * f * alpha * 1e-12 * sigT
    ph = c * E["L"] * E["z"]
    if L0_km > 0:
        ph = ph + c * L0_km * delta * E["eps"]
        if common:
            ph = ph + c * L0_km * E["z0"]
    return ph


def cluster_sigma_star(E, crit, thr=1.0, weighted=True, f=F0, alpha=ALPHA_SMF, L0_km=0.0, delta=0.0, common=True):
    a = E["a"] if weighted else None
    N = E["N"]
    g = lambda ls: loss_stat(eta_inst(cluster_phases(E, math.exp(ls), f, alpha, L0_km, delta, common), a), crit, N) - thr
    return math.exp(brentq(g, math.log(1e-6), math.log(10.0), xtol=1e-10, rtol=1e-12))
