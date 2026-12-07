# -*- coding: utf-8 -*-
"""Архитектуры распределения опорного сигнала: А (общая магистраль и разветвление) и Б (прямые волокна от удалённого блока до каждого узла).
Ансамбль – кластер R = 100 м, N = 8, 100000 конфигураций, зерно 101 (кэш build_k_cache.py cluster).
Б1: волокна в одном кабеле (общее поле на магистрали), независимая часть delta = 1,5 %;
Б2: волокна в отдельных каналах, боковой шаг s_c, Q_ij = Q_ij(A) + 2[K_c(0) - K_c(d_ij)], d_ij = |i-j| s_c;
Б3: «веер» – прямые трассы из точки C на расстоянии L0 до узлов (лучи, I_rays);
Б0: точечная модель без интегральной корреляции вдоль трассы (для сравнения).
Запуск: python scripts/architectures.py [check]; готовые блоки пропускаются. Результат: architectures.json."""
import _bootstrap  # noqa: F401
import sys, os, json, time
import numpy as np
from core_integral import *
C4 = str(CACHE / "architectures"); os.makedirs(C4, exist_ok=True)
K_ROUTE, ELL, N0, SEED, R_CL = 1.4, 0.5, 8, 101, 0.1
OUT = "architectures.json"
res = json.load(open(os.path.join(HERE, OUT), encoding="utf-8")) if os.path.exists(os.path.join(HERE, OUT)) else {}
save = lambda: dump(res, OUT)
DELTA = 0.015


def rec(name, Q, W, sub, extra=None):
    if name in res: return
    t = time.time()
    r = conf_stats_boot(Q, W)
    if extra: r.update(extra)
    r["sec"] = time.time() - t
    res[name] = r; save()
    print(name, {k: (round(v, 3) if isinstance(v, float) else v) for k, v in r.items() if k in ("tau_power_s", "tau_p95_s", "gamma_95", "frac_over", "n")}, flush=True)


def fan_Q(L0, n):
    p = f"{C4}/fan_L0_{L0:g}_n{n}.npy"
    if os.path.exists(p): return np.load(p)
    E = cluster_ens_xy(N0, R_CL, 100000, SEED)
    E = dict(E, n=n, x=E["x"][:n], y=E["y"][:n])
    t = time.time(); Q = Q_fan(E, L0, ELL, K_ROUTE); np.save(p, Q); print("веер Q", L0, n, time.time() - t, "с", flush=True)
    return Q


def check():
    """проверка: (а) K_c(d) против kij_polylines; (б) Б2: Q_branch + Q_corr против полилиний для случайных пар; (в) веер: I_rays против полилиний"""
    out = {}
    L0, d = 5.0, 0.01
    a = kij_polylines(np.array([[0, 0.], [L0, 0.]]), np.array([[0, d], [L0, d]]), ELL, 0.5)
    out["Kc_d10m_quad"] = K_corridor_offset(L0, d, ELL); out["Kc_d10m_poly"] = a
    E = cluster_ens_xy(N0, R_CL, 100000, SEED)
    rows = []
    for ci in range(6):
        i, j = 0, 3 + ci % 4
        P = {m: np.array([[-L0, 0.0], [0.0, 0.0], K_ROUTE * np.array([E["x"][ci, m], E["y"][ci, m]])]) for m in (i, j)}
        for s_c in (0.001, 0.01, 0.1):
            dij = abs(i - j) * s_c
            Pi = P[i] + np.array([[0, 0.0], [0, 0.0], [0, 0.0]]); Pj = P[j]
            Pi = Pi.copy(); Pj = Pj.copy(); Pi[:2, 1] += 0.0; Pj[:2, 1] += dij
            Kii = kij_polylines(Pi, Pi, ELL, 0.5, same=True); Kjj = kij_polylines(Pj, Pj, ELL, 0.5, same=True); Kij = kij_polylines(Pi, Pj, ELL, 0.5)
            Qpoly = Kii + Kjj - 2 * Kij
            Qm = qmat_from_K(kmat_integral(dict(E, n=1, r=E["r"][ci:ci+1], th=E["th"][ci:ci+1]), ELL, K_ROUTE, "B"))[0, i, j] + Q_corridor_offset(L0, dij, ELL)
            rows.append((ci, j, s_c, Qpoly, Qm))
    out["lateral"] = rows
    out["lateral_max_rel_err"] = max(abs(r[3] - r[4]) / r[3] for r in rows if r[3] > 0.05); out["lateral_max_abs_err"] = max(abs(r[3] - r[4]) for r in rows)
    rows = []
    for ci in range(6):
        Ef = dict(E, n=1, x=E["x"][ci:ci+1], y=E["y"][ci:ci+1])
        Q = Q_fan(Ef, L0, ELL, K_ROUTE)[0]
        for (i, j) in ((0, 1), (2, 5), (3, 7)):
            Pn = lambda m: np.array([[-L0, 0.0], K_ROUTE * np.array([E["x"][ci, m], E["y"][ci, m]])])
            Pi, Pj = Pn(i), Pn(j)
            Qp = kij_polylines(Pi, Pi, ELL, 0.5, same=True) + kij_polylines(Pj, Pj, ELL, 0.5, same=True) - 2 * kij_polylines(Pi, Pj, ELL, 0.5)
            rows.append((ci, i, j, Qp, float(Q[i, j])))
    out["fan"] = rows; out["fan_max_rel_err"] = max(abs(r[3] - r[4]) / r[3] for r in rows if r[3] > 0.05); out["fan_max_abs_err"] = max(abs(r[3] - r[4]) for r in rows)
    print(json.dumps({k: v for k, v in out.items() if k not in ("lateral", "fan")}, ensure_ascii=False))
    res["check"] = out; save()


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "check":
        check(); sys.exit()
    c = np.load(f"{CACHE}/cluster.npz")
    Wv = pair_weights(c["a"]); We = np.full(Wv.shape, 1.0 / N0 ** 2)
    Qp, Qi = qmat_from_K(c["Kp"]), qmat_from_K(c["Ki"])
    r = c["r"]; dist = c["dist"]
    for mn, Q in (("точечная", Qp), ("интегральная", Qi)):
        for wn, W in (("веса", Wv), ("равные", We)):
            rec(f"А|{mn}|{wn}", Q, W, "5.1")
    for L0 in (5.0, 20.0):
        for mn, Q in (("точечная", Qp), ("интегральная", Qi)):
            for wn, W in (("веса", Wv), ("равные", We)):
                Q2, W2 = prep_scenario(Q, W, dL0_km=DELTA * L0)
                rec(f"Б1 L0={L0:g}|δ=1,5 %|{mn}|{wn}", Q2, W2, "5.1", dict(L0=L0, delta=DELTA))
    # Б0: точечная модель без корреляции вдоль трассы: theta_i = (L0 + k r_i) dT_i, corr = exp(-d/l)
    for L0 in (5.0, 20.0):
        L = L0 + K_ROUTE * r
        Kb = L[:, :, None] * L[:, None, :] * np.exp(-dist / ELL)
        rec(f"Б0 L0={L0:g}|точечная, отдельные волокна|веса", qmat_from_K(Kb), Wv, "5.1", dict(L0=L0))
    # Б2: боковой шаг
    for L0 in (5.0, 20.0):
        for s_m in (1, 3, 10, 30, 100):
            idx = np.arange(N0)
            qc = np.array([[Q_corridor_offset(L0, abs(i - j) * s_m * 1e-3, ELL) for j in idx] for i in idx])
            rec(f"Б2 L0={L0:g}|шаг {s_m} м|интегральная|веса", Qi + qc[None], Wv, "5.1", dict(L0=L0, pitch_m=s_m, Qcorr_adjacent=float(qc[0, 1])))
    # Б3: веер
    for L0, n in ((5.0, 100000), (20.0, 20000)):
        Qf = fan_Q(L0, n)
        for wn, W in (("веса", Wv[:n]), ("равные", We[:n])):
            rec(f"Б3 L0={L0:g}|веер|интегральная|{wn}|n{n}", Qf, W, "5.1", dict(L0=L0))
        Qa = Qi[:n]
        rec(f"А|интегральная|веса|n{n}", Qa, Wv[:n], "5.1")
