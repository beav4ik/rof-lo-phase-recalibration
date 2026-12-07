# -*- coding: utf-8 -*-
"""Шумовая потеря от фазового шума источника: s2max = 4 int S, s2inf = 2 int S, полоса 10 Гц – 1 МГц; поправки на тепловой вклад
в разность задержек (фиксированное поле, затем усреднение) и на член alpha*dL0*(dT_i' - dT_j').
Спектр S_phi – как в phase_noise.py. Результаты проверяются против phase_noise.json (ключ check_vs_phase_noise).
Время 1–2 мин; зерно 7. Результат: noise_loss.json."""
import _bootstrap  # noqa: F401
import sys, types, math, json, os, time
import numpy as np
from core_integral import *
import core
from core import ensemble, phases, eta_inst, sigma_star, tau_etsi
from cluster import cluster_ens, cluster_sigma_star

OUT = "noise_loss.json"
res = {}
t0 = time.time()
TAU_KM = 1.4682 / 299792458.0 * 1e3                     # с/км, n_g = 1,4682
ALPHA = 39e-12                                           # с/(км К)
F_REF, F_C = 20e9, 136e9
SHIFT = 20 * math.log10(F_C / F_REF)
FG = np.linspace(10.0, 1e6, 2_000_001)                    # шаг 0,5 Гц, как в phase_noise.py
_fp = np.log10([100, 1e4, 1e5, 1e6]); _Lp = [-70, -95, -115, -140]

def L_el(f): return np.interp(np.log10(f), _fp, _Lp) + SHIFT
def L_ph(f): return np.where(f < 100, -96.0, -96.0 - 20 * np.log10(f / 100.0)) + SHIFT
OSC = {"electronic": L_el, "photonic": L_ph}
S = {o: 2 * 10 ** (fn(FG) / 10) for o, fn in OSC.items()}

def band_int(o, f1, f2, power=0):
    m = (FG >= f1) & (FG <= f2)
    return float(np.trapezoid(S[o][m] * FG[m] ** power, FG[m]))

# 0. условия серии (фиксируются до счёта)
res["conditions"] = dict(
    band_Hz=[10, 1e6], grid="равномерная, шаг 0,5 Гц, 2 000 001 точка", shift_dB=SHIFT, n_g=1.4682, tau_per_km_us=TAU_KM * 1e6,
    S_phi="2 * 10^(L/10), L – однополосный уровень, дБн/Гц", alpha_s_per_kmK=ALPHA,
    cases=dict(cluster="R = 100 м, N = 8, ℓ = 0,5 км, k = 1,4, амплитуды по бюджету радиолинии, n = 20000, зерно 7, σ_T = σ* точечной модели по средней мощности",
               onetier="R = 5 км, N = 8, ℓ = 0,5 км, k = 1,4, равные амплитуды, n = 20000, зерно 7, σ_T = σ* точечной модели по средней мощности"),
    delta_terms="δL0 = 75 м (δ = 1,5 %, L0 = 5 км) и 300 м (L0 = 20 км); σ_T = σ* схемы без магистрали (завышение: с магистралью σ* меньше); z' независимы по узлам",
    bound="ΔG ≤ −10 lg[1 − (1/2)(1 − Σ w_i²) s²], w_i = a_i/Σ a_j; s² = s²max или s²∞ (из e^(−x) ≥ 1 − x), формула (S10)")

# 1. спектр и интегралы; сверка с phase_noise.json
I = {o: band_int(o, 10, 1e6) for o in S}
s2max = {o: 4 * I[o] for o in S}; s2inf = {o: 2 * I[o] for o in S}
res["integrals"] = dict(int_S_df=I, s2max_4intS=s2max, s2inf_2intS=s2inf)
r6 = json.load(open(str(find_result("phase_noise.json")), encoding="utf-8"))
res["check_vs_phase_noise"] = {o: dict(int_S=I[o], ref=r6["integral_S_df"][o], rel_diff=I[o] / r6["integral_S_df"][o] - 1) for o in S}
# контроль интеграла на логарифмической сетке
lg = np.logspace(1, 6, 400001)
res["check_log_grid"] = {o: float(np.trapezoid(2 * 10 ** (OSC[o](lg) / 10), lg)) / I[o] - 1 for o in S}
# вклад полос
res["band_contrib"] = {o: {f"{a}–{b} Гц": band_int(o, a, b) / I[o] for a, b in ((10, 100), (100, 1e3), (1e3, 1e4), (1e4, 1e5), (1e5, 1e6))} for o in S}
res["band_sensitivity_s2max"] = {o: {f"{a}–{b:g} Гц": 4 * band_int(o, a, b) for a, b in ((10, 1e6), (100, 1e6), (10, 1e5))} for o in S}

# 2. оценка (S10)
def r10(sw2, s2): return -10 * math.log10(1 - 0.5 * (1 - sw2) * s2)
def exact_eq(N, s2): return -10 * math.log10(1.0 / N + (N - 1.0) / N * math.exp(-s2 / 2))
E = cluster_ens(8, 0.1, 0.5, 20000, 7)
w = E["a"] / E["a"].sum(1, keepdims=True); sw2 = (w ** 2).sum(1)
res["weights_cluster"] = dict(sum_w2_mean=float(sw2.mean()), sum_w2_min=float(sw2.min()), sum_w2_max=float(sw2.max()))
tab = {}
for o in S:
    for N in (4, 8, 16):
        tab[f"{o}|равные N={N}"] = {nm: dict(bound_dB=r10(1.0 / N, s), exact_all_pairs_dB=exact_eq(N, s))
                                   for nm, s in (("s2max", s2max[o]), ("s2inf", s2inf[o]))}
    tab[f"{o}|кластер, веса (Σw² = {sw2.mean():.3f})"] = {nm: dict(bound_dB=r10(float(sw2.mean()), s), bound_worst_conf_dB=r10(float(sw2.max()), s))
                                                          for nm, s in (("s2max", s2max[o]), ("s2inf", s2inf[o]))}
res["bound_table_dB"] = tab
res["which_gives_0p03"] = dict(electronic_N8_s2max_dB=r10(1 / 8, s2max["electronic"]), electronic_N8_s2inf_dB=r10(1 / 8, s2inf["electronic"]),
    photonic_N8_s2max_dB=r10(1 / 8, s2max["photonic"]), photonic_N8_s2inf_dB=r10(1 / 8, s2inf["photonic"]))
print("point N=8 электронный: s2max %.5f дБ, s2inf %.5f дБ" % (res["which_gives_0p03"]["electronic_N8_s2max_dB"], res["which_gives_0p03"]["electronic_N8_s2inf_dB"]))

# 3. таблица s2(dtau): точная, мелкая сетка по lg dtau
DT = np.logspace(-9, -3, 361)
def s2_exact(o, d): return float(np.trapezoid(4 * S[o] * np.sin(np.pi * FG * d) ** 2, FG))
c2 = {o: float(4 * np.pi ** 2 * np.trapezoid(S[o] * FG ** 2, FG)) for o in S}      # s2 ≈ c2 dtau^2 при малых dtau
TAB = {o: np.array([s2_exact(o, d) for d in DT]) for o in S}
res["small_delay_coeff_c2_per_s2"] = c2
res["check_c2_at_1e-9"] = {o: TAB[o][0] / (c2[o] * 1e-18) - 1 for o in S}
def s2_of(o, d):
    d = np.abs(d); x = np.log(np.maximum(d, 1e-9))
    v = np.exp(np.interp(x, np.log(DT), np.log(TAB[o])))
    return np.where(d < 1e-9, c2[o] * d ** 2, v)
res["sigma2_at_delays"] = {f"{d:g} с": {o: s2_exact(o, d) for o in S} for d in (1e-12, 1e-9, 1e-7, 1e-6, 5e-6, 3.4e-5, 1e-4)}
print("таблица s2(dtau): %.0f с" % (time.time() - t0))

# 4. Монте-Карло: номинальные задержки, + тепловой вклад, + член dL0
def eta_cond(phi, a, s2p):
    n, N = phi.shape
    A = np.ones((n, N)) if a is None else a
    c = np.cos(phi[:, :, None] - phi[:, None, :]) * np.exp(-s2p / 2) * A[:, :, None] * A[:, None, :]
    return c.sum((1, 2)) / A.sum(1) ** 2

def p_loss(eta): return -10 * math.log10(eta.mean())
def paired_db(e1, e0):
    """разность потерь по средней мощности e1 против e0 (дБ) и её 1σ по конфигурациям"""
    m0 = e0.mean(); d = e1 - e0
    return -10 / math.log(10) * d.mean() / m0, 10 / math.log(10) * d.std(ddof=1) / math.sqrt(len(d)) / m0

def case(name, L, z, a, eps, sig_th, dL0_list):
    N = L.shape[1]; out = dict(sigma_T_mK=sig_th * 1e3, dtau_thermal_rms_ps=float(np.std(ALPHA * L * z * sig_th) * 1e12))
    dL = L[:, :, None] - L[:, None, :]
    dtau_nom = dL * TAU_KM
    out["dtau_nominal_rms_pair_ps"] = float(np.sqrt((dtau_nom ** 2).sum() / (len(L) * N * (N - 1))) * 1e12)
    thermal = ALPHA * (L * z * sig_th)
    dtau_th = thermal[:, :, None] - thermal[:, None, :]
    ph = phases(L, z, sig_th); idx = np.arange(N)
    out["thermal_only_loss_dB"] = p_loss(eta_inst(ph, a))
    for o in S:
        def eta_for(dtau):
            s2p = s2_of(o, dtau); s2p[:, idx, idx] = 0.0
            return eta_cond(ph, a, s2p), s2p
        e_nom, s_nom = eta_for(dtau_nom)
        e_th, s_th = eta_for(dtau_nom + dtau_th)
        r = dict(noise_loss_nominal_dB=p_loss(e_nom) - out["thermal_only_loss_dB"], total_loss_nominal_dB=p_loss(e_nom), s2_mean_offdiag_nominal=float(s_nom.sum() / (len(L) * N * (N - 1))),
                 s2_max=float(s_nom.max()))
        d, se = paired_db(e_th, e_nom)
        r["thermal_delay_correction_dB"] = d; r["thermal_delay_correction_se_dB"] = se
        r["thermal_delay_rel_to_noise_loss"] = d / r["noise_loss_nominal_dB"] if r["noise_loss_nominal_dB"] else None
        r["s2_rel_change_thermal"] = float(s_th.sum() / s_nom.sum() - 1)
        for dL0 in dL0_list:
            dd = ALPHA * dL0 * sig_th * (eps[:, :, None] - eps[:, None, :])
            e_d, _ = eta_for(dtau_nom + dtau_th + dd)
            d2, se2 = paired_db(e_d, e_th)
            r[f"dL0_{dL0*1e3:g}m_extra_correction_dB"] = d2; r[f"dL0_{dL0*1e3:g}m_extra_se_dB"] = se2
            r[f"dL0_{dL0*1e3:g}m_dtau_rms_ps"] = float(np.std(ALPHA * dL0 * sig_th * eps) * np.sqrt(2) * 1e12)
        # нижняя граница: пара с равными номинальными задержками (Δτ_nom = 0) – вся разность от тепловых членов
        r["pair_equal_nominal_s2_at_dtau_rms"] = float(c2[o] * (out["dtau_thermal_rms_ps"] * 1e-12 * math.sqrt(2)) ** 2)
        out[o] = r
    return out

sig_cl = cluster_sigma_star(E, "power", 1.0, True)
res["cluster"] = case("cluster", E["L"], E["z"], E["a"], E["eps"], sig_cl, (0.075, 0.3))
res["cluster"]["sigma_star_point_power_mK"] = sig_cl * 1e3; res["cluster"]["tau_s"] = tau_etsi(sig_cl)
print("кластер: %.0f с" % (time.time() - t0))
L1, z1 = ensemble(8, 5.0, 0.5, 20000, 7, 1.4)
sig_ot = sigma_star(L1, z1, "power", 1.0, N=8)
eps1 = np.random.default_rng(77).standard_normal(L1.shape)
res["onetier"] = case("onetier", L1, z1, None, eps1, sig_ot, (0.075, 0.3))
res["onetier"]["sigma_star_point_power_mK"] = sig_ot * 1e3; res["onetier"]["tau_s"] = tau_etsi(sig_ot)
# сверка с phase_noise.json: потеря от шума и интервал при учёте шума (одноярусная 0,0008 дБ, 0,7504 с против 0,7507 с)
def tau_with_noise(L, z, a, o, N):
    dtau = (L[:, :, None] - L[:, None, :]) * TAU_KM; s2p = s2_of(o, dtau); s2p[:, np.arange(N), np.arange(N)] = 0
    g = lambda ls: p_loss(eta_cond(phases(L, z, math.exp(ls)), a, s2p)) - 1.0
    return tau_etsi(math.exp(brentq(g, math.log(1e-5), math.log(5.0), xtol=1e-10)))
for nm, (L, z, a, N) in {"cluster": (E["L"][:6000], E["z"][:6000], E["a"][:6000], 8), "onetier": (L1[:6000], z1[:6000], None, 8)}.items():
    if nm == "cluster":
        res["tau_with_noise_" + nm] = {o: tau_with_noise(L, z, a, o, N) for o in S}
    else:
        res["tau_with_noise_" + nm] = {o: tau_with_noise(L, z, a, o, N) for o in S}
    res["tau_with_noise_" + nm]["without_noise_same_subset_s"] = tau_etsi(sigma_star(L, z, "power", 1.0, a=a, N=N))
res["time_s"] = time.time() - t0
dump(res, OUT)
print(json.dumps({k: res[k] for k in ("which_gives_0p03", "check_vs_phase_noise", "cluster", "onetier")}, ensure_ascii=False, indent=1, default=float)[:6000])
