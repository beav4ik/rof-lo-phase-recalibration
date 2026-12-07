# -*- coding: utf-8 -*-
"""Проверка вычислителя K_ij (формула (5) статьи) для произвольных трасс: прямая ветвь против (7) статьи и g(x);
радиальный вычислитель I_rays против общего вычислителя для ломаных и против прямого перебора.
Время около минуты. Результат: kij_check.json."""
import _bootstrap  # noqa: F401
import numpy as np, math, time
from core_integral import *
from core_integral import _rect_same_line

t0 = time.time()
out = {}

# 1. g(x): численная двойная сумма по прямой ветви (без точной формулы на диагонали) против (7) статьи
rows = []
for L, ell in ((0.14, 0.5), (0.14, 0.1), (5.0, 0.5), (7.0, 0.5), (1.0, 1.0), (0.05, 0.5)):
    # (a) ломаная из n коллинеарных отрезков, двойная сумма по панелям (диагональные блоки – точные)
    n_seg = 12
    P = np.stack([np.linspace(0, L, n_seg + 1), np.zeros(n_seg + 1)], 1)
    K_num_split = kij_polylines(P, P, ell, panel_max=1.0, same=True)
    # (b) один отрезок, двойная сумма GL без особого обращения с диагональю (излом на диагонали) – оценка погрешности «наивной» суммы
    P1 = np.array([[0.0, 0.0], [L, 0.0]])
    K_naive = {pm: kij_polylines(P1, P1, ell, panel_max=pm, same=False) for pm in (1.0, 0.25, 0.05)}
    # (c) I_rays при c=1 (излом по диагонали вынесен в границы панелей)
    K_rays = float(I_rays_chunked([L], [L], [1.0], ell)[0])
    exact = float(K_straight_exact(L, ell))
    x = L / ell
    rows.append(dict(L_km=L, ell_km=ell, x=x, g_R5=float(g_func(x)), K_exact=exact, g_from_K_split=K_num_split / L ** 2,
                     g_naive_panel1=K_naive[1.0] / L ** 2, g_naive_panel025=K_naive[0.25] / L ** 2, g_naive_panel005=K_naive[0.05] / L ** 2,
                     g_rays_c1=K_rays / L ** 2, relerr_split=K_num_split / exact - 1, relerr_rays_c1=K_rays / exact - 1,
                     relerr_naive_panel1=K_naive[1.0] / exact - 1, relerr_naive_panel005=K_naive[0.05] / exact - 1))
out["g_check"] = rows
for r in rows: print({k: (round(v, 6) if isinstance(v, float) else v) for k, v in r.items()})
out["control_g_reference"] = {"L=0.14,l=0.5": (float(g_func(0.14 / 0.5)), 0.91), "L=0.14,l=0.1": (float(g_func(0.14 / 0.1)), 0.66),
                              "L=5,l=0.5": (float(g_func(5 / 0.5)), 0.18), "L=7,l=0.5": (float(g_func(7 / 0.5)), 0.13)}
print(out["control_g_reference"])
print("1/g (завышение собственной дисперсии точечной моделью):", {k: 1 / v[0] for k, v in out["control_g_reference"].items()})

# 2. I_rays против общего вычислителя ломаных (разные лучи) и против прямого перебора (мелкая середина)
rng = np.random.default_rng(7)
cases = []
for ell in (0.1, 0.5, 2.0):
    for _ in range(8):
        a = rng.uniform(0.01, 7.0); b = rng.uniform(0.01, 7.0)
        th = rng.choice([rng.uniform(0, math.pi), 1e-3, 0.05, 3.0, math.pi - 1e-3])
        c = math.cos(th)
        PA = np.array([[0, 0], [a, 0.0]]); PB = np.array([[0, 0], [b * c, b * math.sin(th)]])
        K_poly = kij_polylines(PA, PB, ell, panel_max=0.2)
        K_r = float(I_rays_chunked([a], [b], [c], ell)[0])
        cases.append(dict(ell=ell, a=a, b=b, theta=th, K_rays=K_r, K_polyline=K_poly, relerr=K_r / K_poly - 1))
rel = np.array([c["relerr"] for c in cases])
out["rays_vs_polyline"] = dict(n=len(cases), max_abs_relerr=float(np.abs(rel).max()), median_abs_relerr=float(np.median(np.abs(rel))))
print("I_rays vs polyline:", out["rays_vs_polyline"])
# точный случай c = 1
ex = []
for ell in (0.1, 0.5):
    for a, b in ((1.0, 3.0), (0.2, 7.0), (5.0, 5.0)):
        Kr = float(I_rays_chunked([a], [b], [1.0], ell)[0]); Ke = float(_rect_same_line(0, a, 0, b, ell))
        ex.append(dict(ell=ell, a=a, b=b, K_rays=Kr, K_exact=Ke, relerr=Kr / Ke - 1))
out["rays_c1_exact"] = ex
print("c=1:", max(abs(e["relerr"]) for e in ex))
# ломаная с изломом (общий случай (5) статьи): трасса i – прямая, трасса j – «уголок»; сходимость по размеру панели
PA = np.array([[0, 0], [1.0, 0.0]]); PB = np.array([[0, 0], [0.5, 0.5], [0.5, 1.5]])
out["polyline_convergence"] = {str(pm): kij_polylines(PA, PB, 0.3, panel_max=pm) for pm in (1.0, 0.5, 0.2, 0.1, 0.05)}
print(out["polyline_convergence"])
# предельные случаи: ell -> большое (K -> L1 L2), ell -> малое (K -> 0 при разных лучах)
out["limits"] = dict(ell_big=float(I_rays_chunked([1.0], [0.7], [0.3], 1e4)[0]) / 0.7, ell_small=float(I_rays_chunked([1.0], [0.7], [0.3], 1e-3)[0]))
print(out["limits"])
out["time_s"] = time.time() - t0
dump(out, "kij_check.json")
print("time", out["time_s"])
