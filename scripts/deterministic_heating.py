# -*- coding: utf-8 -*-
"""Детерминированный нагрев Delta T_i = v tau для всех узлов: phi_i - phi_j = c (L_i - L_j) v tau (S5).
При однородном нагреве theta_i = int dT dl = L_i v tau точно, поэтому точечная и интегральная модели совпадают;
различие моделей проявляется только в случайном сценарии (sigma_T = v tau/2 или v tau), он считается здесь же для сравнения.
1) кластер (R = 100 м, N = 8, k = 1,4): формула (S9); точная формула E eta = 1/N + (N-1)/N |m(x)|^2 (квадратура); прямой МК по конфигурациям:
   средняя мощность и 95-й процентиль потерь, равные амплитуды и веса радиолинии (абонент в круге).
2) одноярусная схема (R = 5 км, равные амплитуды): то же.
3) случайный сценарий: средняя мощность (квадратура) и p95 потерь по конфигурациям при тепловом усреднении.
Время около 10 мин; готовые блоки пропускаются.
Результат: deterministic_heating.json."""
import _bootstrap  # noqa: F401
import os, json, time, math
import numpy as np
from core_integral import *

OUT = "deterministic_heating.json"
res = json.load(open(os.path.join(HERE, OUT), encoding="utf-8")) if os.path.exists(os.path.join(HERE, OUT)) else {}
def save(): dump(res, OUT)
K = 1.4; N0 = 8; V = V_ETSI; G0 = 1.0
V0 = 1 - 10 ** (-G0 / 10)
t0 = time.time()
res["conditions"] = dict(N=8, G0_dB=1.0, V0=V0, f_GHz=136, alpha=39.0, k=K, v_K_per_s=V, C_PHI=C_PHI, amplitudes="равные, и веса радиолинии (кластер)",
                         heat="Delta T_i = v tau для всех узлов, равное для всех",
                         seeds="кластер веса: 101 (n=200000); равные: 8 независимых зёрен 3000+i по 250000 конфигураций; одноярусная: то же",
                         eta="точная |sum w exp(j phi)|^2, не разложение (S7)")
save()


def tau_S9(R_km, N=N0):
    """(S9): tau = 1/(c v k R) sqrt(18 N V0/(N-1))"""
    return math.sqrt(18 * N * V0 / (N - 1)) / (C_PHI * V * K * R_km)


def mx_abs2(x, n=400):
    """|m(x)|^2, m(x) = int_0^1 2u e^{j x u} du"""
    xg, wg = np.polynomial.legendre.leggauss(n)
    u = 0.5 * (xg + 1); w = 0.5 * wg
    m = np.sum(2 * u * np.exp(1j * x * u) * w)
    return float(abs(m) ** 2)


def tau_power_quad(R_km, N=N0):
    """точная средняя по конфигурациям мощность при детерминированных фазах (равные амплитуды): 1/N + (N-1)/N |m|^2 = 10^-0.1"""
    tgt = 10 ** (-G0 / 10)
    f = lambda ls: 1.0 / N + (N - 1) / N * mx_abs2(C_PHI * V * K * R_km * math.exp(ls)) - tgt
    return math.exp(brentq(f, math.log(1e-3), math.log(1e4), xtol=1e-12))


def eq_ens(N, R_km, n, seed):
    rng = np.random.default_rng(seed)
    return R_km * np.sqrt(rng.random((n, N)))                   # радиусы узлов (равные амплитуды: от положения абонента не зависит)


def loss_cfg(r, tau, a=None):
    return -10 * np.log10(np.maximum(eta_det(C_PHI * V * tau * K * r, a), 1e-300))


def tau_pct(r, q, a=None, lo=1e-3, hi=1e4, G=G0):
    f = lambda lt: float(np.percentile(loss_cfg(r, math.exp(lt), a), q)) - G
    return math.exp(brentq(f, math.log(lo), math.log(hi), xtol=1e-10))


def tau_mean_power(r, a=None, lo=1e-3, hi=1e4):
    f = lambda lt: -10 * math.log10(float(eta_det(C_PHI * V * math.exp(lt) * K * r, a).mean())) - G0
    return math.exp(brentq(f, math.log(lo), math.log(hi), xtol=1e-10))


# ---------------------------------------------------------------- 4.1 / 4.2 равные амплитуды: кластер и одноярусная
for name, R in (("кластер R=100 м", 0.1), ("одноярусная R=5 км", 5.0)):
    key = "det_equal|" + name
    if key in res: continue
    row = dict(R_km=R, tau_S9=tau_S9(R), tau_power_quad=tau_power_quad(R))
    P, P95, P50, FR, FR14 = [], [], [], [], []
    for i in range(8):
        r = eq_ens(N0, R, 250000, 3000 + i)
        tp = tau_mean_power(r)
        P.append(tp)
        P95.append(tau_pct(r, 95)); P50.append(tau_pct(r, 50))
        FR.append(float(np.mean(loss_cfg(r, tp) > G0)))               # доля конфигураций с потерей > 1 дБ при tau по средней мощности
        FR14.append(float(np.mean(loss_cfg(r, row["tau_S9"]) > G0)))
    ms = lambda v: (float(np.mean(v)), float(np.std(v, ddof=1)))
    row.update(tau_power_MC=ms(P), tau_p95_MC=ms(P95), tau_p50_MC=ms(P50), frac_exceed_at_tau_power=ms(FR), frac_exceed_at_tau_S9=ms(FR14))
    # потеря на среднем по мощности и p95 при tau по (S9)
    r = eq_ens(N0, R, 250000, 3000)
    row["at_tau_S9"] = dict(mean_power_loss_dB=-10 * math.log10(float(eta_det(C_PHI * V * row["tau_S9"] * K * r).mean())),
                             p95_loss_dB=float(np.percentile(loss_cfg(r, row["tau_S9"]), 95)))
    # приближение (S7): V_w = (c v tau)^2 Var(L); средняя V_w против 1 - mean(eta) в tau_power
    Lr = K * r
    row["Vw_at_tau_power_quad"] = dict(Vw_mean=float((C_PHI * V * row["tau_power_quad"]) ** 2 * Lr.var(axis=1).mean()),
                                        one_minus_eta_exact=1 - float(eta_det(C_PHI * V * row["tau_power_quad"] * Lr).mean()), V0=V0)
    res[key] = row; save()
    print(key, "tau_S9", round(row["tau_S9"], 3), "quad", round(row["tau_power_quad"], 3), "MC", row["tau_power_MC"], "p95", row["tau_p95_MC"], "frac", row["frac_exceed_at_tau_power"], flush=True)

# ---------------------------------------------------------------- 4.1 кластер с весами радиолинии
if "det_weighted|кластер" not in res:
    E = cluster_ens_xy(N0, 0.1, 200000, 101)
    r, a = E["r"], E["a"]
    row = dict(tau_power=tau_mean_power(r, a), tau_p95=tau_pct(r, 95, a), tau_p50=tau_pct(r, 50, a))
    row["frac_exceed_at_tau_power"] = float(np.mean(loss_cfg(r, row["tau_power"], a) > G0))
    # то же на n=40000 (как S1) – для оценки влияния n
    E4 = cluster_ens_xy(N0, 0.1, 40000, 101)
    row["tau_power_n40000"] = tau_mean_power(E4["r"], E4["a"]); row["tau_p95_n40000"] = tau_pct(E4["r"], 95, E4["a"])
    res["det_weighted|кластер"] = row; save()
    print("weighted", row, flush=True)

# ---------------------------------------------------------------- 4.3 случайный сценарий для сравнения
def thermal_power_cfg(Qm, w, sigma):
    """средняя по тепловому полю мощность каждой конфигурации (8): sum_ij w_i w_j exp(-c^2 sigma^2 Q_ij / 2); Qm (n,N,N), w (n,N)"""
    ex = np.exp(-0.5 * (C_PHI * sigma) ** 2 * Qm)
    return np.einsum("ni,nij,nj->n", w, ex, w)


def sig_star_pct(Qm, w, q, G=G0):
    """sigma_T (К), при котором q-й процентиль потерь по конфигурациям (потеря по тепловому среднему) равен G; q=None – средняя мощность"""
    def f(ls):
        p = thermal_power_cfg(Qm, w, math.exp(ls))
        if q is None:
            return -10 * math.log10(float(p.mean())) - G
        return float(np.percentile(-10 * np.log10(p), q)) - G
    return math.exp(brentq(f, math.log(1e-6), math.log(30.0), xtol=1e-10, rtol=1e-12))


for name, R, n, ell in (("кластер R=100 м", 0.1, 20000, 0.5), ("одноярусная R=5 км", 5.0, 5000, 0.5)):
    key = "random_equal|" + name
    if key in res: continue
    t1 = time.time()
    E = cluster_ens_xy(N0, R, n, 777)
    w = np.full((n, N0), 1.0 / N0)
    Kint = kmat_integral(E, ell, K)
    dg = np.einsum("nii->ni", Kint)
    Qi = dg[:, :, None] + dg[:, None, :] - 2 * Kint
    L = K * E["r"]
    dist = np.hypot(E["x"][:, :, None] - E["x"][:, None, :], E["y"][:, :, None] - E["y"][:, None, :])
    Qp = L[:, :, None] ** 2 + L[:, None, :] ** 2 - 2 * np.exp(-dist / ell) * L[:, :, None] * L[:, None, :]
    row = {}
    for mname, Qm in (("точечная", Qp), ("интегральная B", Qi)):
        sp = sig_star_pct(Qm, w, None); s95 = sig_star_pct(Qm, w, 95)
        p_at = thermal_power_cfg(Qm, w, sp)
        row[mname] = dict(sigma_power_mK=sp * 1e3, sigma_p95_mK=s95 * 1e3,
                          tau_power_s_half=tau_etsi(sp), tau_p95_s_half=tau_etsi(s95),
                          tau_power_s_full=tau_etsi(sp) / 2, tau_p95_s_full=tau_etsi(s95) / 2,
                          frac_exceed_at_sigma_power=float(np.mean(-10 * np.log10(p_at) > G0)))
    row["n"] = n; row["sec"] = time.time() - t1
    res[key] = row; save()
    print(key, {m: (round(v["tau_power_s_half"], 2), round(v["tau_p95_s_half"], 2), round(v["frac_exceed_at_sigma_power"], 3)) for m, v in row.items() if isinstance(v, dict)}, flush=True)
res["time_s"] = time.time() - t0; save()
print("time", res["time_s"])
