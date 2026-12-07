# -*- coding: utf-8 -*-
"""Асимптотики, beta(N,kappa), закон масштабирования и предел L_corr -> inf. Запуск: python scripts/beta_asymptotics.py (результаты beta_asymptotics.json, beta_table.csv, beta_meandB.csv)"""
import _bootstrap  # noqa: F401
import numpy as np, math, csv
from core import *
from paths import scale, OUT
import quad as q

out = {}
eta_th = 10 ** (-0.1)
# --- g(kappa) = E[u1^2+u2^2-2 u1 u2 exp(-kappa q)] / ... : E[sigma12^2]/ (2 pi f alpha k R sigma)^2
def g_of_kappa(kap):
    return 1.0 - 2.0 * q.J(0.0, kap, 96, kind="u1u2")
out["g_kappa"] = {str(k): g_of_kappa(k) for k in (0.0, 0.01, 0.1, 0.5, 1, 2, 5, 10, 100, 1e3, 1e5)}
out["g_limits"] = dict(kappa0=1 / 9, kappa_inf=1.0)
# --- малые A: E[eta] ~ 1 - (N-1)/N * A g ;  beta_small = sqrt(2 N (1-eta_th)/((N-1) g))
Ns = [2, 4, 8, 16, 32]
kaps = [0.0, 0.01, 0.03, 0.1, 0.3, 1, 3, 10, 30, 100, 300, 1000, 1e5]
rows = []
for N in Ns:
    for kap in kaps:
        if kap == 0.0:
            Af = q.A_star(N, 0, 1.0, Jfun=lambda A: q.J_kappa_0(A))
        elif kap >= 1e5:
            Af = q.A_star(N, 0, 1.0, Jfun=lambda A: q.J_kappa_inf(A))
        else:
            Af = q.A_star(N, kap, 1.0, 64)
        gk = g_of_kappa(kap) if 0 < kap < 1e5 else (1 / 9 if kap == 0 else 1.0)
        b = math.sqrt(2 * Af)
        bs = math.sqrt(2 * N * (1 - eta_th) / ((N - 1) * gk))
        rows.append(dict(N=N, kappa=kap, beta_exact=b, beta_small_A=bs, rel_err_small_A=bs / b - 1, A_star=Af, g=gk))
with open(OUT / "beta_table.csv", "w", newline="", encoding="utf-8") as fh:
    w = csv.DictWriter(fh, fieldnames=list(rows[0].keys())); w.writeheader(); w.writerows(rows)
out["beta_rows"] = rows
# пределы в явном виде
out["limits_formulas"] = dict(
    kappa_inf="J = ((1-exp(-A))/A)^2",
    kappa_0="J = E exp(-A (u1-u2)^2), u_i ~ плотность 2u",
    small_A="E[eta] ~ 1 - (N-1)/N * g(kappa) * A;  beta_small = sqrt(2 N (1-10^(-thr/10)) / ((N-1) g(kappa))), g(0)=1/9, g(inf)=1",
    large_A_kappa_inf="J ~ 1/A^2 -> E[eta] -> 1/N + (N-1)/(N A^2)")
# --- проверка закона sigma* = beta/(2 pi f alpha k R) и tau* = 2 sigma*/v : 4 точки, MC (мощность) против квадратуры
pts = [dict(N=8, R=5.0, Lc=0.5, f=136e9, al=39.0, k=1.4),
       dict(N=8, R=1.0, Lc=0.5, f=126.5e9, al=3.7, k=1.3),
       dict(N=4, R=45.0, Lc=2.0, f=145.5e9, al=39.0, k=1.5),
       dict(N=16, R=0.2, Lc=0.1, f=136e9, al=39.0, k=1.4)]
chk = []
for p in pts:
    kap = p["R"] / p["Lc"]
    b = q.beta(p["N"], kap, 1.0, 96)
    c = 2 * math.pi * p["f"] * p["al"] * 1e-12 * p["k"] * p["R"]
    sig_law = b / c
    L, z = ensemble(p["N"], p["R"], p["Lc"], scale(220000), 21, p["k"])
    s_mc = sigma_star(L, z, "power", 1.0, f=p["f"], alpha=p["al"], N=p["N"])
    s_md = sigma_star(L, z, "meandB", 1.0, f=p["f"], alpha=p["al"], N=p["N"])
    chk.append(dict(**p, kappa=kap, beta=b, sigma_law_mK=sig_law * 1e3, sigma_MC_power_mK=s_mc * 1e3, rel_diff=s_mc / sig_law - 1,
                    tau_law_s=2 * sig_law / V_ETSI, tau_MC_power_s=2 * s_mc / V_ETSI, sigma_MC_meandB_mK=s_md * 1e3,
                    tau_MC_meandB_s=2 * s_md / V_ETSI))
out["scaling_check"] = chk
# beta для критерия «средняя мгновенная потеря» (MC, R=1 км, k=1): beta_md(N, kappa)
brow = []
for N in (2, 4, 8, 16):
    for kap in (0.1, 1, 10, 100):
        L, z = ensemble(N, 1.0, 1.0 / kap, scale(100000), 31, 1.0)
        sm = sigma_star(L, z, "meandB", 1.0, N=N)
        sp = sigma_star(L, z, "power", 1.0, N=N)
        c = 2 * math.pi * F0 * ALPHA_SMF * 1e-12 * 1.0 * 1.0
        brow.append(dict(N=N, kappa=kap, beta_meandB_MC=c * sm, beta_power_MC=c * sp, beta_power_quad=q.beta(N, kap, 1.0, 64)))
out["beta_meandB_table"] = brow
with open(OUT / "beta_meandB.csv", "w", newline="", encoding="utf-8") as fh:
    w = csv.DictWriter(fh, fieldnames=list(brow[0].keys())); w.writeheader(); w.writerows(brow)

# ---------------- предел L_corr -> inf ----------------
N, R, k = 8, 5.0, 1.4
r4 = {}
for sig in (1e-3, 3.13e-3, 6e-3):
    A = q.A_from_sigma(sig, R, F0, ALPHA_SMF, k)
    Eq = 1 / N + (N - 1) / N * q.J_kappa_0(A)
    L, z = ensemble(N, R, 1e6, scale(220000), 41, k)          # код: L_corr = 1e6 км
    eta = eta_inst(phases(L, z, sig))
    # контроль: поле строго общее (одно z для всех узлов)
    z1 = np.repeat(z[:, :1], N, axis=1)
    eta1 = eta_inst(phases(L, z1, sig))
    # контроль: одинаковые длины при общем поле -> потерь нет
    Leq = np.full_like(L, 3.5)
    eta_eq = eta_inst(phases(Leq, z1, sig))
    r4[str(sig)] = dict(A=A, E_eta_analytic=Eq, E_eta_MC_codeLcorr1e6km=float(eta.mean()), E_eta_MC_common_field=float(eta1.mean()),
                        max_abs_z_spread=float(np.abs(z - z1).max()), E_eta_equal_lengths=float(eta_eq.mean()),
                        loss_analytic_dB=-10 * math.log10(Eq), loss_MC_dB=-10 * math.log10(eta.mean()))
out["asymptotic_check"] = r4
# критические sigma*, tau* при L_corr -> inf: 3 критерия; аналитика J_kappa_0 (мощность)
Ainf = q.A_star(N, 0, 1.0, Jfun=lambda A: q.J_kappa_0(A))
s_inf_an = math.sqrt(2 * Ainf) / (2 * math.pi * F0 * ALPHA_SMF * 1e-12 * k * R)
L, z = ensemble(N, R, 1e6, scale(220000), 41, k)
r4s = dict(power_analytic=dict(sigma_mK=s_inf_an * 1e3, tau_s=tau_etsi(s_inf_an)))
for crit in ("power", "meandB", "p95"):
    s = sigma_star(L, z, crit, 1.0, N=N)
    r4s[crit + "_MC"] = dict(sigma_mK=s * 1e3, tau_s=tau_etsi(s))
out["asymptotic_sigma_star"] = r4s
L, z = ensemble(N, R, 0.5, scale(220000), 41, k)
out["asymptotic_reference_Lc500m_power"] = dict(sigma_mK=sigma_star(L, z, "power", 1.0, N=N) * 1e3)
out["asymptotic_ratio_tau_Linf_to_Lc500"] = r4s["power_analytic"]["sigma_mK"] / out["asymptotic_reference_Lc500m_power"]["sigma_mK"]
for kk in ("g_kappa", "scaling_check", "asymptotic_check", "asymptotic_sigma_star", "asymptotic_reference_Lc500m_power", "asymptotic_ratio_tau_Linf_to_Lc500"):
    print(kk, out[kk])
import pandas as pd
print(pd.DataFrame(rows).pivot(index="kappa", columns="N", values="beta_exact").round(4))
print(pd.DataFrame(rows).pivot(index="kappa", columns="N", values="rel_err_small_A").round(3))
print(pd.DataFrame(brow))
dump(out, "beta_asymptotics.json")
