# -*- coding: utf-8 -*-
"""Два критерия (средняя мощность, средняя потеря в дБ), квадратура J, сверка Монте-Карло с квадратурой. Запуск: python scripts/criteria_check.py (результат criteria_check.json)"""
import _bootstrap  # noqa: F401
import numpy as np, math, time
from core import *
from paths import scale, OUT
import quad as q

out = {}
N, R, Lc, k = 8, 5.0, 0.5, 1.4
kap = R / Lc
# сходимость квадратуры
sig = 3.13e-3
A = q.A_from_sigma(sig, R, F0, ALPHA_SMF, k)
out["A_at_3.13mK"] = A
out["J_convergence"] = {str(n): q.J(A, kap, n) for n in (32, 64, 96, 128, 192)}
# Монте-Карло: 2.2e5 реализаций, три независимых зерна
out["MC_vs_quad"] = {}
Eq = q.Eeta(N, A, kap, 128)
vals = []
for seed in (11, 12, 13):
    L, z = ensemble(N, R, Lc, scale(220000), seed, k)
    eta = eta_inst(phases(L, z, sig))
    vals.append(float(eta.mean()))
    if seed == 11:
        loss = -10 * np.log10(eta)
        out["percentiles_at_3.13mK_seed11"] = {p: float(np.percentile(loss, p)) for p in (5, 50, 95)}
        out["mean_inst_loss_at_3.13mK"] = float(loss.mean())
        out["frac_loss_over_1dB"] = float((loss > 1).mean())
for seed in (14, 15):   # ещё два зерна для процентилей
    L, z = ensemble(N, R, Lc, scale(220000), seed, k)
    loss = -10 * np.log10(eta_inst(phases(L, z, sig)))
    out[f"percentiles_at_3.13mK_seed{seed}"] = {p: float(np.percentile(loss, p)) for p in (5, 95)}
out["MC_vs_quad"] = dict(E_eta_quad=Eq, E_eta_MC_seeds=vals, MC_mean=float(np.mean(vals)), MC_std_of_mean=float(np.std(vals, ddof=1)),
                         loss_quad_dB=-10 * math.log10(Eq), loss_MC_dB=-10 * math.log10(np.mean(vals)))
# критические sigma и tau* по трём критериям: квадратура (мощность) и MC
sA = q.A_star(N, kap, 1.0, 128)
sig_quad = math.sqrt(2 * sA) / (2 * math.pi * F0 * ALPHA_SMF * 1e-12 * k * R)
out["tau_star"] = {"power_quad": dict(sigma_mK=sig_quad * 1e3, tau_s=tau_etsi(sig_quad))}
big = {}
for seed in (11, 12, 13):
    L, z = ensemble(N, R, Lc, scale(220000), seed, k)
    for crit in ("power", "meandB", "p95"):
        s = sigma_star(L, z, crit, 1.0, N=N)
        big.setdefault(crit, []).append(tau_etsi(s))
for crit, v in big.items():
    out["tau_star"][crit + "_MC220k"] = dict(tau_s_seeds=v, mean=float(np.mean(v)), std=float(np.std(v, ddof=1)))
# процентили на самом пороге: при sigma* (критерий meandB) – распределение потерь
L, z = ensemble(N, R, Lc, scale(220000), 11, k)
s_md = sigma_star(L, z, "meandB", 1.0, N=N)
loss = -10 * np.log10(eta_inst(phases(L, z, s_md)))
out["distribution_at_sigma_meandB"] = dict(sigma_mK=s_md * 1e3, p05=float(np.percentile(loss, 5)), p50=float(np.percentile(loss, 50)),
                                           p95=float(np.percentile(loss, 95)), power_loss=-10 * math.log10(10 ** (-loss / 10)).__class__(1) if False else float(-10 * np.log10(np.mean(10 ** (-loss / 10)))))
s_p95 = sigma_star(L, z, "p95", 1.0, N=N)
loss = -10 * np.log10(eta_inst(phases(L, z, s_p95)))
out["distribution_at_sigma_p95"] = dict(sigma_mK=s_p95 * 1e3, p05=float(np.percentile(loss, 5)), p50=float(np.percentile(loss, 50)),
                                        mean_inst=float(loss.mean()), power_loss=float(-10 * np.log10(np.mean(10 ** (-loss / 10)))))
# доля реализаций с потерей > порога на sigma* (для рекомендации): три критерия
fr = {}
for crit, s in (("power", sig_quad), ("meandB", s_md), ("p95", s_p95)):
    loss = -10 * np.log10(eta_inst(phases(L, z, s)))
    fr[crit] = dict(sigma_mK=s * 1e3, frac_over_1dB=float((loss > 1).mean()), mean_dB=float(loss.mean()))
out["frac_over_1dB_at_sigma_star"] = fr
for kk, v in out.items(): print(kk, v)
dump(out, "criteria_check.json")
