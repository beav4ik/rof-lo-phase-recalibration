# -*- coding: utf-8 -*-
"""Дисперсия и схема гетеродина, зависимость интервала от порога, быстрые механизмы (вибрация, PMD, дрейф длины волны), чувствительность к alpha. Запуск: python scripts/dispersion_misc.py (результат dispersion_misc.json)"""
import _bootstrap  # noqa: F401
import math, numpy as np
from core import *
from paths import scale
from cluster import cluster_ens, cluster_sigma_star
c0 = 299792458.0
lam = 1550e-9; f = F0
D = 17e-6          # с/м^2 (17 пс/(нм км))
S0 = 92.0          # с/м^3 (0,092 пс/(нм^2 км), верхняя норма G.652)
out = {}
# --- DSB-IM + прямое детектирование: P_rf ~ cos^2(pi D lam^2 L f^2 / c)
for Dpsnmkm in (16.0, 17.0, 18.0):
    Dm = Dpsnmkm * 1e-6
    out[f"first_null_m_D{Dpsnmkm:g}"] = c0 / (2 * Dm * lam ** 2 * f ** 2)
Lfade = np.linspace(0, 1000, 2001)
fade = np.cos(math.pi * D * lam ** 2 * Lfade * f ** 2 / c0) ** 2
out["fade_dB_at_m"] = {str(L): float(10 * math.log10(max(math.cos(math.pi * D * lam ** 2 * L * f ** 2 / c0) ** 2, 1e-12))) for L in (50, 100, 150, 198, 250, 300, 400, 500)}
out["null_spacing_m"] = 2 * c0 / (2 * D * lam ** 2 * f ** 2) / 2 * 2 / 2   # расстояние между провалами = c/(D lam^2 f^2)
out["null_spacing_m"] = c0 / (D * lam ** 2 * f ** 2)
out["fraction_of_length_where_fade_below_-3dB"] = float(np.mean(10 * np.log10(np.maximum(fade, 1e-12)) < -3))
# --- схема без замирания: оптическая гетеродинная смесь двух когерентных тонов (подавленная несущая, боковые полосы +-f/2)
dlam = lam ** 2 * f / c0
out["tone_spacing_nm"] = dlam * 1e9
out["dispersive_group_delay_diff_ps_per_km"] = D * dlam * 1e3 * 1e12 * 1e-3   # D[с/м^2]*dlam[м]*1000 м -> с/км
out["dispersive_group_delay_diff_ps_per_km"] = D * dlam * 1e3 * 1e12
# фаза биения: нечётные члены; остаточный кубический (S0)
beta3 = (lam ** 2 / (2 * math.pi * c0)) ** 2 * (S0 + 2 * D / lam)
Om = 2 * math.pi * f
out["beta3_s3_per_m"] = beta3
out["cubic_phase_rad_per_km"] = beta3 * Om ** 3 / 24 * 1e3
# фазовый шум лазера через дисперсионную разность задержек: var = 2 pi dnu * dtau_disp
rows = {}
for L_km in (0.1, 0.3, 5, 20, 63):
    dtau = D * dlam * L_km * 1e3
    rows[str(L_km)] = dict(dtau_disp_ps=dtau * 1e12, **{f"var_rad2_dnu{int(dn/1e3)}kHz": 2 * math.pi * dn * dtau for dn in (1e4, 1e5, 1e6)})
out["laser_linewidth_phase_noise"] = rows
out["note_linewidth"] = "ширина линии лазера 10 кГц–1 МГц – допущение авторов (диапазон от внешних резонаторов до DFB); var(phi(t)-phi(t-dtau)) = 2 pi dnu dtau для лоренцевой линии"
# сравнение с асимметричной схемой: вклад dD/dT к alpha. dD/dT = S0 * d(lambda0)/dT, d(lambda0)/dT = 0,03 нм/К (допущение авторов, порядок; 0,01–0,1)
for dl0 in (0.01, 0.03, 0.1):
    dDdT = S0 * dl0 * 1e-9
    out[f"asym_scheme_ratio_dD_to_alpha_dl0_{dl0}nm_per_K"] = lam ** 2 * f * dDdT / (2 * c0 * ALPHA_SMF * 1e-15)   # alpha в с/м/К
    # alpha: 39 пс/км/К = 3,9e-14 с/м/К
out["asym_scheme_ratio_check_alpha_s_per_m_K"] = ALPHA_SMF * 1e-12 / 1e3
for dl0 in (0.01, 0.03, 0.1):
    dDdT = S0 * dl0 * 1e-9
    out[f"asym_scheme_ratio_dD_to_alpha_dl0_{dl0}nm_per_K"] = lam ** 2 * f * dDdT / (2 * c0 * ALPHA_SMF * 1e-12 / 1e3)
# мощность: затухание 0,2 дБ/км (G.652), РЧ-мощность биения ~ P_opt^2
out["rf_power_slope_dB_per_km"] = 2 * 0.2
out["rf_diff_dB_cluster_branches_0.56km"] = 2 * 0.2 * 0.56
out["rf_diff_dB_single_tier_44km"] = 2 * 0.2 * 44
# --- tau* от порога
thr = [0.5, 0.75, 1.0, 1.5, 2.0, 2.5, 3.0]
L, z = ensemble(8, 5.0, 0.5, scale(220000), 11, 1.4)
E = cluster_ens(8, 0.1, 0.5, scale(40000), 101)
ph = {}
for t in thr:
    r = {}
    for crit in ("meandB", "power", "p95"):
        r[f"single_{crit}_s"] = tau_etsi(sigma_star(L, z, crit, t, N=8))
        r[f"cluster100_{crit}_s"] = tau_etsi(cluster_sigma_star(E, crit, t, True))
    ph[str(t)] = r
out["F3_threshold"] = ph
# --- чувствительность к alpha +-20 % и 3,7
fa = {}
for al in (31.2, 39.0, 46.8):
    fa[str(al)] = dict(single_s=tau_etsi(sigma_star(L, z, "meandB", 1.0, alpha=al, N=8)), cluster100_s=tau_etsi(cluster_sigma_star(E, "meandB", 1.0, True, alpha=al)))
out["F1_alpha"] = fa
out["F1_note"] = "tau* ∝ 1/alpha точно (sigma* alpha = const), поэтому +-20 % по alpha дают tau*/1,2 и tau*/0,8 (-17 %, +25 %)"
# --- вибрация воздушного кабеля (Gozzard 2017: sigma_y ~ 1e-11 при 1 с, ~1e-12 свыше 100 с; петля 153,6 км = 2x76,8 км)
def mech_ps_per_km(tau):
    sy = 1e-11 * tau ** -0.5 if tau <= 100.0 else 1e-12
    return sy * tau / 153.6 * 1e12
mech = {}
Ls = cluster_ens(8, 0.1, 0.5, scale(40000), 101)["L"]
Lr = float(np.sqrt(np.mean((Ls[:, :, None] - Ls[:, None, :]) ** 2)))   # rms разности длин ветвей, км
mech["rms_branch_length_difference_km_cluster100"] = Lr
for name, s_star, Ldiff in (("single_R5", 3.1322e-3, 5.0), ("cluster_Rk100", cluster_sigma_star(E, "meandB", 1.0, True), Lr)):
    tau = tau_etsi(s_star)
    # для воздушной подвески интервал не ETSI: берём типичные tau
    for tau_i in (1.0, 10.0, 76.0, 600.0):
        d = mech_ps_per_km(tau_i)
        mech[f"{name}|tau={tau_i}"] = dict(mech_delay_ps_per_km=d, thermal_critical_ps_per_km=ALPHA_SMF * s_star * 1e12 / 1e12,
                                          ratio=d / (ALPHA_SMF * s_star), phase_rad_for_rms_length_diff=2 * math.pi * f * d * 1e-12 * Ldiff)
out["F5_vibration"] = mech
# PMD: DGD = PMD * sqrt(L); фаза <= 2 pi f DGD
pm = {}
for pmd in (0.1, 0.2):
    for Lk in (0.3, 5.0, 7.0, 20.0, 63.0):
        dgd = pmd * math.sqrt(Lk)
        pm[f"PMD={pmd}|L={Lk}"] = dict(DGD_ps=dgd, phase_bound_rad=2 * math.pi * f * dgd * 1e-12, loss_dB_if_rms_phase_is_bound=-10 * math.log10(math.exp(-(2 * math.pi * f * dgd * 1e-12) ** 2)))
out["F5_PMD"] = pm
# дрейф длины волны лазера: фаза = 2 pi f D dL dlam
ld = {}
for dl_pm in (1, 10, 100):
    for name, dLk in (("cluster_rms_diff", Lr), ("cluster_max_0.56", 0.56), ("single_R5_7km", 7.0), ("single_R45_44km", 44.0)):
        ph_ = 2 * math.pi * f * (D * 1e3 * dLk * dl_pm * 1e-12) * 1e-12 * 1e12 / 1e3 * 1e3
        ld[f"dlam={dl_pm}pm|{name}"] = 2 * math.pi * f * (17e-12 / (1e-9 * 1e3)) * (dLk * 1e3) * (dl_pm * 1e-12)
out["F5_laser_wavelength_drift_phase_rad"] = ld
out["F5_laser_note"] = "при гетеродинировании двух тонов от одного лазера дрейф частоты лазера общий; в разность ветвей он входит только через дисперсию: phi = 2 pi f D dL dlam"
for k, v in out.items():
    if k in ("F3_threshold",): continue
    print(k, v if not isinstance(v, dict) else {a: (b if not isinstance(b, dict) else {x: round(y, 6) if isinstance(y, float) else y for x, y in b.items()}) for a, b in list(v.items())[:40]})
print("F3", {k: {a: round(b, 3) for a, b in v.items()} for k, v in ph.items()})
dump(out, "dispersion_misc.json")
