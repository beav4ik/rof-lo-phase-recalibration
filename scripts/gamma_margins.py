# -*- coding: utf-8 -*-
"""Распределение по раскладкам узлов потери по средней мощности при данной раскладке (формула (8), усреднение по тепловому полю),
коэффициенты запаса gamma_p = tau*_p / tau*.  Запуск: python scripts/gamma_margins.py  (несколько минут; результат gamma_margins.json)
Для раскладки (положения узлов, абонента) средняя по тепловому полю мощность
    eta_bar = sum_ij a_i a_j exp(-sigma_ij^2/2) / (sum a)^2,
    sigma_ij^2 = (2 pi f alpha sigma_T)^2 [ L_i^2 + L_j^2 - 2 L_i L_j exp(-d_ij/L_corr) ] (+ 2 (L0 delta)^2 (2 pi f alpha sigma_T)^2 при i != j).
tau* – по средней мощности -10 lg E_раскладок[eta_bar]; tau*_p – p-й процентиль по раскладкам потери -10 lg eta_bar равен порогу."""
import _bootstrap  # noqa: F401
import math, time, itertools, json
import numpy as np
from scipy.optimize import brentq
from core import F0, ALPHA_SMF, V_ETSI, dump
from paths import scale
import quad as q

C0 = 2 * math.pi * F0 * ALPHA_SMF * 1e-12      # рад на (км * К)
H_REL_M, GAMMA_DB_KM = 8.5, 1.0


def build_single(N, R, Lc, n, seed, k=1.4):
    rng = np.random.default_rng(seed)
    u = rng.random((n, N)); th = rng.random((n, N)) * 2 * np.pi
    r = R * np.sqrt(u); x, y = r * np.cos(th), r * np.sin(th)
    return _pack(k * r, x, y, Lc, np.ones((n, N)), 0.0, N)


def build_cluster(N, Rk, Lc, n, seed, k=1.4, weighted=True, h_m=H_REL_M, gamma=GAMMA_DB_KM, L0=0.0, delta=0.0):
    rng = np.random.default_rng(seed)
    u = rng.random((n, N)); th = rng.random((n, N)) * 2 * np.pi
    r = Rk * np.sqrt(u); x, y = r * np.cos(th), r * np.sin(th)
    ru = Rk * np.sqrt(rng.random(n)); tu = rng.random(n) * 2 * np.pi
    sx, sy = ru * np.cos(tu), ru * np.sin(tu)
    d = np.sqrt((x - sx[:, None]) ** 2 + (y - sy[:, None]) ** 2 + (h_m / 1000.0) ** 2)
    a = (1.0 / d) * 10 ** (-gamma * d / 20.0) if weighted else np.ones((n, N))
    return _pack(k * r, x, y, Lc, a, (L0 * delta) ** 2, N)


def _pack(L, x, y, Lc, a, ind2, N):
    dist = np.hypot(x[:, :, None] - x[:, None, :], y[:, :, None] - y[:, None, :])
    rho = np.exp(-dist / Lc)
    Q = L[:, :, None] ** 2 + L[:, None, :] ** 2 - 2 * L[:, :, None] * L[:, None, :] * rho
    off = 1 - np.eye(N)
    Q = Q + 2 * ind2 * off[None]
    W = a[:, :, None] * a[:, None, :] / a.sum(1)[:, None, None] ** 2
    return dict(Q=Q.reshape(len(L), -1).astype(np.float64), W=W.reshape(len(L), -1), N=N)


def eta_bar(G, sig):
    """средняя по тепловому полю нормированная мощность каждой раскладки при sigma_T = sig (К)"""
    return (G["W"] * np.exp(-0.5 * (C0 * sig) ** 2 * G["Q"])).sum(1)


def loss_dB(G, sig):
    return -10 * np.log10(eta_bar(G, sig))


def _solve(fun, lo=1e-5, hi=1.0):
    return math.exp(brentq(lambda ls: fun(math.exp(ls)), math.log(lo), math.log(hi), xtol=1e-11, rtol=1e-12))


def sigma_power(G, thr=1.0):
    return _solve(lambda s: -10 * math.log10(eta_bar(G, s).mean()) - thr)


def sigma_mean_dB(G, thr=1.0):
    return _solve(lambda s: loss_dB(G, s).mean() - thr)


def sigma_pct(G, p, thr=1.0):
    return _solve(lambda s: float(np.quantile(loss_dB(G, s), p / 100.0)) - thr)


def tau(s):
    return 2 * s / V_ETSI


def row(G, thr=1.0, ps=(90, 95, 99)):
    sp = sigma_power(G, thr)
    out = dict(sigma_power_mK=sp * 1e3, tau_power_s=tau(sp))
    for p in ps:
        s = sigma_pct(G, p, thr)
        out[f"gamma_{p}"] = s / sp
        out[f"tau_{p}_s"] = tau(s)
    L = loss_dB(G, sp)
    out["at_sigma_power"] = dict(frac_over_thr=float((L > thr).mean()), p05=float(np.quantile(L, .05)), p50=float(np.quantile(L, .5)), p95=float(np.quantile(L, .95)))
    sm = sigma_mean_dB(G, thr)
    out["tau_meanInstDB_layoutAvg_s"] = tau(sm)
    return out


if __name__ == "__main__":
    t0 = time.time()
    out = {"meta": dict(note="loss per layout = -10 lg eta_bar(layout); tau* = power criterion over layouts; gamma_p = tau_p/tau*; ETSI 0.5 C/min, SMF-28, 136 GHz, thr 1 dB, k=1.4",
                        n_layouts="100000 (N=4,8), 50000 (N=16)", seeds="single 11; cluster 101")}
    # 1. проверка по квадратуре
    G = build_single(8, 5.0, 0.5, scale(100000), 11)
    A = q.A_from_sigma(3.13e-3, 5.0, F0, ALPHA_SMF, 1.4)
    out["check_quad"] = dict(E_eta_layouts=float(eta_bar(G, 3.13e-3).mean()), E_eta_quad=q.Eeta(8, A, 10.0, 128))
    print("check", out["check_quad"], time.time() - t0)
    # 2. базовые случаи: gamma_p, p = 90/95/99
    base = {}
    base["single_R5km_N8_Lc500"] = row(G)
    for w in (True, False):
        base[f"cluster_Rk100_N8_Lc500_{'weighted' if w else 'equal'}"] = row(build_cluster(8, 0.1, 0.5, scale(100000), 101, weighted=w))
    base["cluster_Rk100_N8_Lc500_weighted_L0_5km_delta1.5pct"] = row(build_cluster(8, 0.1, 0.5, scale(100000), 101, L0=5.0, delta=0.015))
    out["base"] = base
    for k_, v in base.items(): print(k_, {a: (round(b, 4) if isinstance(b, float) else b) for a, b in v.items()})
    # 3. gamma_95 от N и kappa
    grid = []
    for scheme, Rlen, Lcs in (("cluster", 0.1, (0.05, 0.1, 0.5, 2.0)), ("single", 5.0, (0.1, 0.5, 2.0, 5.0))):
        for Lc, N in itertools.product(Lcs, (4, 8, 16)):
            n = scale(50000 if N == 16 else 100000)
            Gx = build_cluster(N, Rlen, Lc, n, 101) if scheme == "cluster" else build_single(N, Rlen, Lc, n, 11)
            r = row(Gx, ps=(95,))
            grid.append(dict(scheme=scheme, R_km=Rlen, Lc_km=Lc, kappa=Rlen / Lc, N=N, gamma_95=r["gamma_95"], tau_power_s=r["tau_power_s"], tau_95_s=r["tau_95_s"]))
            print(grid[-1])
    out["grid_gamma95"] = grid
    # 4. зависимость от порога
    thr_rows = {}
    for scheme in ("single", "cluster"):
        for thr in (0.5, 1.0, 2.0, 3.0):
            Gx = build_cluster(8, 0.1, 0.5, scale(100000), 101) if scheme == "cluster" else build_single(8, 5.0, 0.5, scale(100000), 11)
            r = row(Gx, thr, ps=(95,))
            thr_rows[f"{scheme}|{thr}"] = dict(tau_power_s=r["tau_power_s"], tau_95_s=r["tau_95_s"], gamma_95=r["gamma_95"], tau_meanInstDB_layoutAvg_s=r["tau_meanInstDB_layoutAvg_s"])
            print(scheme, thr, thr_rows[f"{scheme}|{thr}"])
    out["threshold"] = thr_rows
    # 5. alpha +-20 % (tau* ~ 1/alpha) и R_k
    rk = {}
    for Rk in (0.05, 0.1, 0.2):
        r = row(build_cluster(8, Rk, 0.5, scale(100000), 101), ps=(95,))
        rk[str(Rk)] = dict(tau_power_s=r["tau_power_s"], tau_95_s=r["tau_95_s"], gamma_95=r["gamma_95"])
    out["cluster_Rk"] = rk
    # 6. асимптоты kappa: предел L_corr -> большое (общее поле) и малое для кластера
    lim = {}
    for Lc in (1e-4, 1e6):
        r = row(build_single(8, 5.0, Lc, scale(100000), 11), ps=(95,))
        lim[str(Lc)] = dict(tau_power_s=r["tau_power_s"], tau_95_s=r["tau_95_s"], gamma_95=r["gamma_95"])
    out["single_Lc_limits_km"] = lim
    print(lim)
    dump(out, "gamma_margins.json")
    print("time", time.time() - t0)
