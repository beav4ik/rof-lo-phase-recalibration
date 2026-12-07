# -*- coding: utf-8 -*-
"""Числа статьи: каждое число берётся из JSON/CSV расчёта и записывается в словарь «токен -> значение (как в тексте статьи)»; SRC – откуда взято.
Каталог результатов: аргумент dir (по умолчанию results_check/, если там нет файлов – эталонный results/)."""
import json, csv, math, os, sys
from pathlib import Path
from paths import OUT, REFERENCE
D = os.environ.get("ZHRE_IN") or str(OUT if (OUT / "gamma_margins.json").exists() else REFERENCE)
def J(name): return json.load(open(os.path.join(D, name), encoding="utf-8"))
G = J("gamma_margins.json"); RG = J("regimes_point.json"); TR = J("trunk.json"); CRIT = J("criteria_check.json"); BETAASY = J("beta_asymptotics.json")
GRID = J("cluster_grid_point.json"); PNOISE = J("phase_noise.json"); MISC = J("dispersion_misc.json")
SOB = {m: J(f"sobol_power_m{m}_n500.json") for m in (8, 11, 13) if os.path.exists(os.path.join(D, f"sobol_power_m{m}_n500.json"))}
BETA = list(csv.DictReader(open(os.path.join(D, "beta_table.csv"), encoding="utf-8")))

TOK, SRC, EN = {}, {}, {}
def fd(x, nd=1):
    return f"{x:.{nd}f}".replace(".", ",")
def sci(x, nd=1):
    m, e = f"{x:.{nd}e}".split("e"); e = int(e)
    sup = str(abs(e)).translate(str.maketrans("0123456789", "⁰¹²³⁴⁵⁶⁷⁸⁹"))
    return f"{m.replace('.', ',')}·10{'⁻' if e < 0 else ''}{sup}"
def dur(t, nd=None, unit=None):
    """секунды -> (число, единица)"""
    u = unit or ("с" if t < 120 else ("мин" if t < 7200 else "ч"))
    v = t if u == "с" else (t / 60 if u == "мин" else t / 3600)
    return v, u
def sg(v):
    """2–3 значащие цифры"""
    if v >= 100: return f"{v:.0f}"
    return fd(v, 1) if v >= 1 else fd(v, 2)
def cell(c, unit=None):
    u = unit or dur(c["median"])[1]
    f = lambda t: sg(dur(t, unit=u)[0])
    return f"{f(c['median'])} ({f(c['p05'])}–{f(c['p95'])}) {u}"
def put(name, val, src, en=None):
    TOK[name] = val; SRC[name] = src
    if en is not None: EN[name] = en
def beta(N, kap):
    for r in BETA:
        if int(r["N"]) == N and abs(float(r["kappa"]) - kap) < 1e-9: return float(r["beta_exact"]), r
    raise KeyError((N, kap))

b = G["base"]; sgl = b["single_R5km_N8_Lc500"]; cw = b["cluster_Rk100_N8_Lc500_weighted"]; ce = b["cluster_Rk100_N8_Lc500_equal"]; ct = b["cluster_Rk100_N8_Lc500_weighted_L0_5km_delta1.5pct"]
P = "gamma_margins.json:base."
# --- базовые ---
put("tau_cl", f"{cw['tau_power_s']:.0f}", P + "cluster_Rk100_N8_Lc500_weighted.tau_power_s")
put("tau_trunk", f"{TR['L0=5|delta=0.015']['tau_power_s']:.0f}", "trunk.json:L0=5|delta=0.015.tau_power_s")
put("trunk_ratio", fd(cw["tau_power_s"] / TR["L0=5|delta=0.015"]["tau_power_s"], 1), "gamma_margins.json:base…weighted.tau_power_s / trunk.json:L0=5|delta=0.015")
put("tau95_cl", f"{cw['tau_95_s']:.0f}", P + "cluster_Rk100_N8_Lc500_weighted.tau_95_s")
put("g95_cl", fd(cw["gamma_95"], 2), P + "cluster_Rk100_N8_Lc500_weighted.gamma_95")
put("g95_sg", fd(sgl["gamma_95"], 2), P + "single_R5km_N8_Lc500.gamma_95")
put("cut95_cl", f"{(1 - cw['gamma_95']) * 100:.0f}", "1 – gamma_margins.json:base…weighted.gamma_95")
put("ratio_cl_sg", f"{cw['tau_power_s'] / sgl['tau_power_s']:.0f}", "gamma_margins.json:base: cluster weighted tau_power_s / single tau_power_s")
put("eq_pct", f"{(1 - ce['tau_power_s'] / cw['tau_power_s']) * 100:.0f}", "1 – gamma_margins.json:base…equal.tau_power_s / …weighted.tau_power_s")
put("over_cl", f"{cw['at_sigma_power']['frac_over_thr'] * 100:.0f}", P + "cluster…weighted.at_sigma_power.frac_over_thr")
put("over_sg", f"{sgl['at_sigma_power']['frac_over_thr'] * 100:.0f}", P + "single_R5km_N8_Lc500.at_sigma_power.frac_over_thr")
put("pc_cl_lo", fd(cw["at_sigma_power"]["p05"], 2), P + "cluster…weighted.at_sigma_power.p05")
put("pc_cl_hi", fd(cw["at_sigma_power"]["p95"], 2), P + "cluster…weighted.at_sigma_power.p95")
a_sg, a_cl = 39.0 * sgl["sigma_power_mK"] * 1e-3, 39.0 * cw["sigma_power_mK"] * 1e-3
put("alpha_sig_sg", fd(a_sg, 3), "39 · gamma_margins.json:base.single_R5km_N8_Lc500.sigma_power_mK")
put("alpha_sig_cl", fd(a_cl, 1), "39 · gamma_margins.json:base…weighted.sigma_power_mK")
import quad as q
bk = q.beta(8, 0.2, 1.0, 64)
put("beta_kcl", fd(bk, 2), "quad.beta(8, 0.2, 1 дБ)")
put("beta_k10", fd(beta(8, 10.0)[0], 2), "beta_table.csv: N=8, kappa=10")
put("neff", fd(GRID["effective_N_weighted_mean"], 2), "cluster_grid_point.json:effective_N_weighted_mean")
put("wmax", fd(GRID["max_weight_mean"], 2), "cluster_grid_point.json:max_weight_mean")
put("spread", fd(GRID["amplitude_spread_dB_median_max_over_min"], 1), "cluster_grid_point.json:amplitude_spread_dB_median_max_over_min")
# --- проверки ---
cq = G["check_quad"]
put("chk_l", fd(cq["E_eta_layouts"], 5), "gamma_margins.json:check_quad.E_eta_layouts")
put("chk_q", fd(cq["E_eta_quad"], 5), "gamma_margins.json:check_quad.E_eta_quad")
put("chk_mc", f"{fd(CRIT['MC_vs_quad']['MC_mean'], 5)} ± {fd(CRIT['MC_vs_quad']['MC_std_of_mean'], 5)}", "criteria_check.json:MC_vs_quad.MC_mean ± MC_std_of_mean")
r4 = BETAASY["asymptotic_check"]["0.00313"]
put("lim_mc", fd(r4["E_eta_MC_codeLcorr1e6km"], 5), "beta_asymptotics.json:asymptotic_check.0.00313.E_eta_MC_codeLcorr1e6km")
put("lim_an", fd(r4["E_eta_analytic"], 5), "beta_asymptotics.json:asymptotic_check.0.00313.E_eta_analytic")
t_inf = BETAASY["asymptotic_sigma_star"]["power_analytic"]["tau_s"]
put("lim_tinf", fd(t_inf, 2), "beta_asymptotics.json:asymptotic_sigma_star.power_analytic.tau_s")
put("lim_t500", fd(sgl["tau_power_s"], 3), P + "single_R5km_N8_Lc500.tau_power_s")
put("lim_ratio", fd(t_inf / sgl["tau_power_s"], 1), "beta_asymptotics.json:asymptotic_sigma_star.power_analytic.tau_s / gamma_margins.json:base.single.tau_power_s")
rows8 = [r for r in BETA if int(r["N"]) == 8]
put("small_lo", fd(min(abs(float(r["rel_err_small_A"])) for r in rows8) * 100, 1), "beta_table.csv: N=8, min |rel_err_small_A|")
put("small_hi", fd(max(abs(float(r["rel_err_small_A"])) for r in rows8) * 100, 1), "beta_table.csv: N=8, max |rel_err_small_A|")
put("beta_0", fd(beta(8, 0.0)[0], 2), "beta_table.csv: N=8, kappa=0")
put("beta_1", fd(beta(8, 1.0)[0], 2), "beta_table.csv: N=8, kappa=1")
put("beta_10", fd(beta(8, 10.0)[0], 2), "beta_table.csv: N=8, kappa=10")
put("beta_inf", fd(beta(8, 100000.0)[0], 2), "beta_table.csv: N=8, kappa=1e5")
put("beta_N4", fd(beta(4, 10.0)[0], 2), "beta_table.csv: N=4, kappa=10")
put("beta_N32", fd(beta(32, 10.0)[0], 2), "beta_table.csv: N=32, kappa=10")
put("cubic", sci(MISC["cubic_phase_rad_per_km"], 1), "dispersion_misc.json:cubic_phase_rad_per_km")
# --- порог, альфа ---
T = G["threshold"]; th = [0.5, 1.0, 2.0, 3.0]
put("thr_cl", " / ".join(f"{T[f'cluster|{t}']['tau_power_s']:.0f}" for t in th), "gamma_margins.json:threshold.cluster|{0.5,1,2,3}.tau_power_s")
put("thr_sg", " / ".join(fd(T[f"single|{t}"]["tau_power_s"], 2) for t in th), "gamma_margins.json:threshold.single|{0.5,1,2,3}.tau_power_s")
put("thr_ratio", fd(T["cluster|1.0"]["tau_power_s"] / T["cluster|0.5"]["tau_power_s"], 1), "gamma_margins.json:threshold.cluster|1.0 / cluster|0.5 (tau_power_s)")
put("thr_g05", fd(T["cluster|0.5"]["gamma_95"], 2), "gamma_margins.json:threshold.cluster|0.5.gamma_95")
put("thr_g3", fd(T["cluster|3.0"]["gamma_95"], 2), "gamma_margins.json:threshold.cluster|3.0.gamma_95")
put("alpha_cl", " / ".join(f"{cw['tau_power_s'] * 39.0 / a:.0f}" for a in (31.2, 39.0, 46.8)), "tau* ∝ 1/alpha (dispersion_misc.json:F1_note) · gamma_margins.json:base…weighted.tau_power_s")
put("alpha_sg", " / ".join(fd(sgl["tau_power_s"] * 39.0 / a, 2) for a in (31.2, 39.0, 46.8)), "tau* ∝ 1/alpha · gamma_margins.json:base.single.tau_power_s")
rk = G["cluster_Rk"]
put("rk_s", " / ".join(f"{rk[k]['tau_power_s']:.0f}" for k in ("0.05", "0.1", "0.2")), "gamma_margins.json:cluster_Rk.{0.05,0.1,0.2}.tau_power_s")
put("k_pct", f"{(1 - TR['k=1.5']['tau_power_s'] / TR['k=1.3']['tau_power_s']) * 100:.0f}", "1 – trunk.json:k=1.5.tau_power_s / k=1.3.tau_power_s")
gr = {(x["scheme"], x["Lc_km"], x["N"]): x for x in G["grid_gamma95"]}
put("n_pct", f"{(1 - gr[('cluster', 0.5, 16)]['tau_power_s'] / gr[('cluster', 0.5, 4)]['tau_power_s']) * 100:.0f}", "1 – gamma_margins.json:grid_gamma95 cluster Lc=0.5 N=16 / N=4 (tau_power_s)")
put("lc_ratio", fd(gr[("cluster", 2.0, 8)]["tau_power_s"] / gr[("cluster", 0.1, 8)]["tau_power_s"], 1), "gamma_margins.json:grid_gamma95 cluster N=8 Lc=2.0 / Lc=0.1 (tau_power_s)")
put("lc_ratio_sg", fd(gr[("single", 2.0, 8)]["tau_power_s"] / gr[("single", 0.1, 8)]["tau_power_s"], 2), "gamma_margins.json:grid_gamma95 single N=8 Lc=2.0 / Lc=0.1 (tau_power_s)")
put("delta5", fd(TR["L0=20|delta=0.05"]["tau_power_s"], 1), "trunk.json:L0=20|delta=0.05.tau_power_s")
put("delta15_20", fd(cw["tau_power_s"] / TR["L0=20|delta=0.015"]["tau_power_s"], 1), "gamma_margins.json:base…weighted.tau_power_s / trunk.json:L0=20|delta=0.015.tau_power_s")
# --- режимы ---
cp, c95, sp = RG["cluster|power|SMF-28"], RG["cluster|p95|SMF-28"], RG["single|power|SMF-28"]
RA, RB, RC, RD = "Воздушный кабель, tau_c=120 с", "Воздушный кабель, tau_c=730 с", "Подземный, консервативный грунт", "Подземный, базовый грунт"
def rng(a, b, key=None, unit=None):
    u = unit or dur(a)[1]
    return f"{sg(dur(a, unit=u)[0])}–{sg(dur(b, unit=u)[0])} {u}"
def rng2(a, b):
    u = dur(a)[1]; return f"{sg(dur(a, unit=u)[0])}–{sg(dur(b, unit=dur(a)[1])[0])} {u}"
put("reg_air_smf", rng2(cp[RA]["median"], cp[RB]["median"]), "regimes_point.json:cluster|power|SMF-28.{tau_c=120,730}.median")
put("reg_gnd_smf", rng2(cp[RC]["median"], cp[RD]["median"]), "regimes_point.json:cluster|power|SMF-28.{подземный консерв., базовый}.median")
put("abs_air", f"{rng2(cp[RA]['median'], cp[RB]['median'])} и {rng2(c95[RA]['median'], c95[RB]['median'])}", "regimes_point.json:cluster|{power,p95}|SMF-28.{tau_c=120,730}.median")
put("abs_ground", f"{rng2(cp[RC]['median'], cp[RD]['median'])} и {rng2(c95[RC]['median'], c95[RD]['median'])}", "regimes_point.json:cluster|{power,p95}|SMF-28.{подземный}.median")
put("etsi_cl", f"{cp['ETSI_s']:.0f} и {c95['ETSI_s']:.0f} с", "regimes_point.json:cluster|{power,p95}|SMF-28.ETSI_s")
put("etsi_sg", f"{fd(sp['ETSI_s'], 2)} и {fd(RG['single|p95|SMF-28']['ETSI_s'], 2)} с", "regimes_point.json:single|{power,p95}|SMF-28.ETSI_s")
put("reg_sg", f"{rng2(sp[RA]['median'], sp[RB]['median'])} (воздушный кабель) и {rng2(sp[RC]['median'], sp[RD]['median'])} (подземный)", "regimes_point.json:single|power|SMF-28.{…}.median")
ra = RG["ratio_cluster_to_single_power_SMF28"]
put("reg_ratio", f"{min(ra.values()):.0f}–{max(ra.values()):.0f}", "regimes_point.json:ratio_cluster_to_single_power_SMF28")
put("extr_pw", f"{RG['cluster|power|SMF-28'][RD]['frac_extrapolated'] * 100:.0f}", "regimes_point.json:cluster|power|SMF-28.Подземный, базовый грунт.frac_extrapolated")
put("extr_95", f"{RG['cluster|p95|SMF-28'][RD]['frac_extrapolated'] * 100:.0f}", "regimes_point.json:cluster|p95|SMF-28.Подземный, базовый грунт.frac_extrapolated")
# --- Соболя ---
if all(m in SOB for m in (8, 11, 13)):
    S13 = SOB[13]; FN = S13["factors"]; ix = {n: i for i, n in enumerate(FN)}
    put("sob_calls", " / ".join(f"{SOB[m]['n_model_calls']:,}".replace(",", " ") for m in (8, 11, 13)), "sobol_power_m{8,11,13}_n500.json:n_model_calls")
    put("sob_R", " / ".join(fd(SOB[m]["ST"][ix["Rk"]], 2) for m in (8, 11, 13)) + f" (95 % ДИ при $2^{{13}}$: {fd(S13['ST_lo'][ix['Rk']], 2)}–{fd(S13['ST_hi'][ix['Rk']], 2)})", "sobol_power_m*.json:ST[Rk], ST_lo, ST_hi")
    put("sob_L", " / ".join(fd(SOB[m]["ST"][ix["Lc"]], 2) for m in (8, 11, 13)) + f" (ДИ {fd(S13['ST_lo'][ix['Lc']], 2)}–{fd(S13['ST_hi'][ix['Lc']], 2)})", "sobol_power_m*.json:ST[Lc], ST_lo, ST_hi")
    small = max(S13["ST"][ix[n]] for n in ("N", "k", "f", "h", "gamma", "w"))
    put("sob_R13", fd(S13["ST"][ix["Rk"]], 2), "sobol_power_m13_n500.json:ST[Rk]")
    put("sob_small", fd(math.ceil(small / 0.005) * 0.005, 3), "sobol_power_m13_n500.json:max ST[N,k,f,h,gamma,w]")
    put("sob_seed", fd(math.ceil(S13["ST"][ix["seed"]] / 0.001) * 0.001, 3), "sobol_power_m13_n500.json:ST[seed]")
    put("sob_sum", fd(S13["sum_S1"], 2), "sobol_power_m13_n500.json:sum_S1")
    put("sob_Rvar", fd(S13["analytic_var_share"]["Rk"], 2), "sobol_power_m13_n500.json:analytic_var_share.Rk")
    put("sob_RL", fd(S13["S1"][ix["Rk"]] + S13["S1"][ix["Lc"]], 2), "sobol_power_m13_n500.json:S1[Rk]+S1[Lc]")
    put("sob_f_an", fd(S13["analytic_var_share"]["f"], 4), "sobol_power_m13_n500.json:analytic_var_share.f")
    put("sob_k_an", fd(S13["analytic_var_share"]["k"], 4), "sobol_power_m13_n500.json:analytic_var_share.k")
    put("sob_f_s1", fd(S13["S1"][ix["f"]], 4), "sobol_power_m13_n500.json:S1[f]")
    put("sob_k_s1", fd(S13["S1"][ix["k"]], 4), "sobol_power_m13_n500.json:S1[k]")
# --- фазовый шум ---
put("pn_sat_e", sci(PNOISE["sigma2_saturation_2intS"]["electronic"], 1) + " рад²", "phase_noise.json:sigma2_saturation_2intS.electronic")
put("pn_sat_p", sci(PNOISE["sigma2_saturation_2intS"]["photonic"], 1) + " рад²", "phase_noise.json:sigma2_saturation_2intS.photonic")
put("pn_44_e", fd(PNOISE["check_section53_44km"]["electronic"]["fine_pair_loss_dB"], 4), "phase_noise.json:check_section53_44km.electronic.fine_pair_loss_dB")
put("pn_44_p", sci(PNOISE["check_section53_44km"]["photonic"]["fine_pair_loss_dB"], 1), "phase_noise.json:check_section53_44km.photonic.fine_pair_loss_dB")
# --- быстрые механизмы ---
V = MISC["F5_vibration"]
put("vib_1", fd(V["single_R5|tau=1.0"]["mech_delay_ps_per_km"], 3), "dispersion_misc.json:F5_vibration.single_R5|tau=1.0.mech_delay_ps_per_km")
put("vib_76", fd(V["single_R5|tau=76.0"]["mech_delay_ps_per_km"], 2), "dispersion_misc.json:F5_vibration…tau=76.0.mech_delay_ps_per_km")
put("vib_600", fd(V["single_R5|tau=600.0"]["mech_delay_ps_per_km"], 2), "dispersion_misc.json:F5_vibration…tau=600.0.mech_delay_ps_per_km")
m1, m76, m600 = (V[f"single_R5|tau={t}"]["mech_delay_ps_per_km"] for t in ("1.0", "76.0", "600.0"))
put("vib_ratio_sg", fd(m76 / a_sg, 1), "dispersion_misc.json:F5_vibration…tau=76 / (39·gamma_margins.json:base.single.sigma_power_mK)")
put("vib_ratio_cl_lo", fd(m1 / a_cl * 100, 2), "dispersion_misc.json:tau=1 / (39·gamma_margins.json:base…weighted.sigma_power_mK)")
put("vib_ratio_cl_hi", f"{m600 / a_cl * 100:.0f}", "dispersion_misc.json:tau=600 / (39·gamma_margins.json:base…weighted.sigma_power_mK)")
put("vib_ratio_cl_76", fd(m76 / a_cl * 100, 1), "dispersion_misc.json:tau=76 / (39·gamma_margins.json:base…weighted.sigma_power_mK)")
put("vib_phase", fd(V["cluster_Rk100|tau=76.0"]["phase_rad_for_rms_length_diff"], 2), "dispersion_misc.json:F5_vibration.cluster_Rk100|tau=76.0.phase_rad_for_rms_length_diff")
put("rf_cl", fd(MISC["rf_diff_dB_cluster_branches_0.56km"], 2), "dispersion_misc.json:rf_diff_dB_cluster_branches_0.56km")
put("rf_sg", fd(MISC["rf_diff_dB_single_tier_44km"], 1), "dispersion_misc.json:rf_diff_dB_single_tier_44km")
