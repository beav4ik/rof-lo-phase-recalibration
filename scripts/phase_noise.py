# -*- coding: utf-8 -*-
"""Фазовый шум источника с полной разностью задержек ветвей (номинальная + тепловая). Запуск: python scripts/phase_noise.py (~2 мин; результат phase_noise.json)"""
import _bootstrap  # noqa: F401
import math, numpy as np
from core import *
from paths import scale
from phase_noise_model import electronic_oscillator_L_dbc, photonic_oscillator_L_dbc, phase_diff_variance
from cluster import cluster_ens, cluster_sigma_star

TAU_PER_KM = 1.4682 / 299792458.0 * 1e3      # с/км (групповой показатель SMF-28 около 1550 нм 1,468: допущение, G.652 не нормирует)
FG = np.linspace(10.0, 1e6, 2_000_001)       # шаг 0,5 Гц: разрешает sin^2 до задержки 1 мс
S = {}
for osc, fn in (("electronic", electronic_oscillator_L_dbc), ("photonic", photonic_oscillator_L_dbc)):
    S[osc] = 2 * 10 ** (fn(FG, F0) / 10)

def sigma2_exact(dtau, osc):
    return np.array([np.trapezoid(4 * S[osc] * np.sin(np.pi * FG * d) ** 2, FG) for d in np.atleast_1d(dtau)])

out = {"tau_per_km_us": TAU_PER_KM * 1e6}
dts = np.concatenate([[0.0], np.logspace(-10, -3.2, 70)])
tab = {o: sigma2_exact(dts, o) for o in S}
out["integral_S_df"] = {o: float(np.trapezoid(S[o], FG)) for o in S}
out["sigma2_saturation_2intS"] = {o: 2 * out["integral_S_df"][o] for o in S}
out["sigma2_strict_max_4intS"] = {o: 4 * out["integral_S_df"][o] for o in S}
def loss_N(N, s2): return -10 * math.log10(1 / N + (N - 1) / N * math.exp(-s2 / 2))
out["upper_bound_loss_dB"] = {f"{o}|N={N}": dict(saturation=loss_N(N, out["sigma2_saturation_2intS"][o]), strict=loss_N(N, out["sigma2_strict_max_4intS"][o]))
                              for o in S for N in (4, 8, 16)}
# контроль старого результата (800 точек, v=2e8 м/с, 44 км)
d44_old = 44e3 / 2.0e8
out["check_section53_44km"] = {o: dict(old_grid800_sigma2=phase_diff_variance(d44_old, F0, o), fine_sigma2=float(sigma2_exact(d44_old, o)[0]),
                                       fine_pair_loss_dB=-10 * math.log10(math.exp(-float(sigma2_exact(d44_old, o)[0]) / 2)),
                                       with_n_g_fine_sigma2=float(sigma2_exact(44 * TAU_PER_KM, o)[0])) for o in S}
out["table_dtau_s"] = list(map(float, dts)); out["table_sigma2"] = {o: list(map(float, tab[o])) for o in S}
out["sigma2_at_lengths"] = {f"{dl} км": {o: float(sigma2_exact(dl * TAU_PER_KM, o)[0]) for o in S} for dl in (0.05, 0.1, 0.3, 0.56, 1, 5, 14, 44, 63)}
def s2_interp(o, d):
    d = np.asarray(d); x = np.log(np.maximum(d, 1e-10)); lt = np.log(dts[1:]); ls = np.log(tab[o][1:] + 1e-300)
    v = np.exp(np.interp(x, lt, ls)); v = np.where(d < 1e-10, tab[o][1] * (d / 1e-10) ** 2, v); return v

def eta_cond(phi, a, s2pair):
    """eta усреднённая по шуму источника при реализованных тепловых фазах: sum a_i a_j exp(-s2_ij/2) cos(phi_i-phi_j) / (sum a)^2"""
    n, N = phi.shape
    A = np.ones((n, N)) if a is None else a
    c = np.cos(phi[:, :, None] - phi[:, None, :]) * np.exp(-s2pair / 2) * A[:, :, None] * A[:, None, :]
    return c.sum((1, 2)) / A.sum(1) ** 2

def run_case(name, L, z, a, N, sig_th, osc_list=("electronic", "photonic")):
    res = {}
    dtn = np.abs(L[:, :, None] - L[:, None, :]) * TAU_PER_KM
    for o in osc_list:
        s2 = s2_interp(o, dtn); idx = np.arange(N); s2[:, idx, idx] = 0
        phi0 = np.zeros_like(L)
        eta_noise_only = eta_cond(phi0, a, s2)
        res[o] = dict(noise_only_loss_mean_dB=float(np.mean(-10 * np.log10(eta_noise_only))), noise_only_loss_max_dB=float((-10 * np.log10(eta_noise_only)).max()),
                      s2_max=float(s2.max()), s2_mean_offdiag=float(s2.sum() / (len(s2) * N * (N - 1))))
        ph = phases(L, z, sig_th)
        e_full = eta_cond(ph, a, s2)
        res[o]["total_loss_meandB_at_sigma_th"] = float(np.mean(-10 * np.log10(np.maximum(e_full, 1e-300))))
        res[o]["thermal_only_meandB_at_sigma_th"] = float(np.mean(-10 * np.log10(eta_inst(ph, a))))
        # tau*: решаем с шумом
        g = lambda ls: float(np.mean(-10 * np.log10(np.maximum(eta_cond(phases(L, z, math.exp(ls)), a, s2), 1e-300)))) - 1.0
        s_star = math.exp(brentq(g, math.log(1e-5), math.log(5.0), xtol=1e-9))
        res[o]["sigma_star_with_noise_mK"] = s_star * 1e3
        res[o]["tau_etsi_with_noise_s"] = tau_etsi(s_star)
    return res

cases = {}
for Rk in (0.05, 0.1, 0.2):
    E = cluster_ens(8, Rk, 0.5, scale(6000, floor=1000), 7)
    s_th = cluster_sigma_star(E, "meandB", 1.0, True)
    r = run_case(f"cluster Rk={Rk}", E["L"], E["z"], E["a"], 8, s_th)
    r["tau_etsi_thermal_only_s"] = tau_etsi(s_th); cases[f"cluster Rk={int(Rk*1e3)} m N=8"] = r
for R in (5.0, 45.0):
    L, z = ensemble(8, R, 0.5, scale(3000, floor=500), 7, 1.4)
    s_th = sigma_star(L, z, "meandB", 1.0, N=8)
    r = run_case(f"single R={R}", L, z, None, 8, s_th)
    r["tau_etsi_thermal_only_s"] = tau_etsi(s_th); cases[f"single-tier R={R:g} km N=8"] = r
out["cases"] = cases
for k, v in out.items():
    if k not in ("table_dtau_s", "table_sigma2", "cases"): print(k, v)
for k, v in cases.items(): print(k, json.dumps(v, ensure_ascii=False)[:900])
dump(out, "phase_noise.json")
