# -*- coding: utf-8 -*-
"""Независимая часть дрейфа магистрали, delta > 0.
1) проверка формулы (13) статьи прямым Монте-Карло с независимой добавкой delta*L0*dT_i' против 1/N + (N-1)/N J e^{-B};
   точечная модель (quad.J) и интегральная (PairQuad), равные амплитуды.
2) таблица beta(N, kappa, eps), eps = delta L0/(kR): точечная модель (N = 4, 8, 16) и интегральная (N = 8).
3) единственность решения: 0 < G0 < 10 lg N.
4) кластер R = 100 м, l = 500 м, L0 = 5 км, delta = 1,5 %: точечная и интегральная модели.
Время около 10 мин; готовые блоки пропускаются.
Результат: trunk_independent_drift.json, beta_point_table.csv, beta_integral_table.csv."""
import _bootstrap  # noqa: F401
import os, json, time, math, csv, itertools
import numpy as np
from core_integral import *
import quad

OUT = "trunk_independent_drift.json"
res = json.load(open(os.path.join(HERE, OUT), encoding="utf-8")) if os.path.exists(os.path.join(HERE, OUT)) else {}
def save(): dump(res, OUT)
K = 1.4; N0 = 8
t0 = time.time()
res["conditions"] = dict(N=8, G0_dB=1.0, f_GHz=136, alpha=39.0, k=K, v_K_per_min=0.5, sigma_T="v tau/2", amplitudes="равные, если не сказано иное",
                         criterion="средняя мощность -10 lg E[eta] = G0", seeds="MC 2.1: 20261120; кластер 2.4: 101 (как S1)")
save()

# ---------------------------------------------------------------- 2.1 проверка (13) статьи
def mc_point(R, ell, kRatio, sigma, dL0, n, seed, N=8):
    """прямой МК: phi_i = c sigma (k r_i z_i + dL0 eps_i); z коррелированы exp(-d/ell); равные амплитуды"""
    rng = np.random.default_rng(seed)
    r = R * np.sqrt(rng.random((n, N))); th = rng.random((n, N)) * 2 * np.pi
    x, y = r * np.cos(th), r * np.sin(th)
    dist = np.hypot(x[:, :, None] - x[:, None, :], y[:, :, None] - y[:, None, :])
    ch = np.linalg.cholesky(np.exp(-dist / ell) + 1e-9 * np.eye(N))
    z = np.einsum("nij,nj->ni", ch, rng.standard_normal((n, N)))
    eps = rng.standard_normal((n, N))
    phi = C_PHI * sigma * (K * r * z + dL0 * eps)
    e = eta_det(phi)
    return float(e.mean()), float(e.std() / math.sqrt(n))


def mc_integral(R, ell, sigma, dL0, n, seed, N=8):
    E = cluster_ens_xy(N, R, n, seed)
    th, _ = thetas_integral(E, ell, K)
    rng = np.random.default_rng(seed + 7)
    eps = rng.standard_normal((n, N))
    phi = C_PHI * sigma * (th + dL0 * eps)
    e = eta_det(phi)
    return float(e.mean()), float(e.std() / math.sqrt(n))


if "delta_check" not in res:
    rows = []
    # (R, ell, dL0, sigma): кластер kappa=0.2 eps~0.54; промежуточный kappa=1, eps=2; одноярусная kappa=10, eps=0.1
    cases = [("кластер", 0.1, 0.5, 0.075, [0.10, 0.20, 0.30]),
             ("промежуточный", 0.1, 0.1, 0.28, [0.08, 0.15]),
             ("одноярусная", 5.0, 0.5, 0.7, [0.002, 0.004])]
    for name, R, ell, dL0, sigs in cases:
        kappa = R / ell; eps = dL0 / (K * R)
        for sg in sigs:
            A = quad.A_from_sigma(sg, R); B = (C_PHI * sg * dL0) ** 2
            Jq = quad.J(A, kappa, 96)
            f_pt = 1.0 / N0 + (N0 - 1) / N0 * Jq * math.exp(-B)
            m_pt, se_pt = mc_point(R, ell, K, sg, dL0, 200000, 20261120)
            q = PairQuad(R, ell, K, "B", 20, 20)
            f_in = 1.0 / N0 + (N0 - 1) / N0 * q.J(sg) * math.exp(-B)
            m_in, se_in = mc_integral(R, ell, sg, dL0, 40000 if R < 1 else 8000, 20261120)
            row = dict(case=name, R_km=R, ell_km=ell, kappa=kappa, eps=eps, sigma_K=sg, A=A, B=B, B_over_2A_eps2=B / (2 * A * eps ** 2),
                       point_formula=f_pt, point_MC=m_pt, point_MC_se=se_pt, point_z=(m_pt - f_pt) / se_pt,
                       integral_formula=f_in, integral_MC=m_in, integral_MC_se=se_in, integral_z=(m_in - f_in) / se_in)
            rows.append(row)
            print(name, sg, "pt", round(f_pt, 5), round(m_pt, 5), "+-", round(se_pt, 5), "int", round(f_in, 5), round(m_in, 5), "+-", round(se_in, 5), flush=True)
    res["delta_check"] = rows; save()
    mz = max(max(abs(r_["point_z"]), abs(r_["integral_z"])) for r_ in rows)
    mxd = max(max(abs(r_["point_MC"] - r_["point_formula"]), abs(r_["integral_MC"] - r_["integral_formula"])) for r_ in rows)

# ---------------------------------------------------------------- 2.2 таблица beta(N, kappa, eps)
KAPPAS = [0.05, 0.1, 0.2, 0.5, 1.0, 2.0, 5.0, 10.0, float("inf")]
EPSS = [0.0, 0.1, 0.25, 0.5, 1.0, 2.0, 5.0]
if "beta_point" not in res:
    bt = {}
    for N in (4, 8, 16):
        bt[str(N)] = {f"{kp}": {f"{e}": beta_point(N, kp, e) for e in EPSS} for kp in KAPPAS}
        print("beta point N", N, flush=True)
    res["beta_point"] = bt; save()
    with open(os.path.join(HERE, "beta_point_table.csv"), "w", newline="", encoding="utf-8") as fh:
        wr = csv.writer(fh); wr.writerow(["N", "kappa"] + [f"eps={e}" for e in EPSS])
        for N in bt:
            for kp in bt[N]:
                wr.writerow([N, kp] + [f"{bt[N][kp][str(e)]:.5f}" for e in EPSS])
    b = res["beta_point"]["8"]

if "beta_integral" not in res:
    bi = {}
    target = 10 ** (-1.0 / 10)
    for kp in [0.05, 0.1, 0.2, 0.5, 1.0, 2.0, 5.0, 10.0]:
        R = 0.1; ell = R / kp
        q = PairQuad(R, ell, K, "B", 20, 20)
        row = {}
        for e in EPSS:
            dL0 = e * K * R
            f = lambda ls: 1.0 / 8 + 7.0 / 8 * q.J(math.exp(ls)) * math.exp(-(C_PHI * math.exp(ls) * dL0) ** 2) - target
            s = math.exp(brentq(f, math.log(1e-7), math.log(30.0), xtol=1e-11, rtol=1e-12))
            row[f"{e}"] = C_PHI * K * R * s
        bi[f"{kp}"] = row
        print("beta integral kappa", kp, {k_: round(v, 3) for k_, v in row.items()}, flush=True)
    res["beta_integral"] = bi; save()
    with open(os.path.join(HERE, "beta_integral_table.csv"), "w", newline="", encoding="utf-8") as fh:
        wr = csv.writer(fh); wr.writerow(["N", "kappa"] + [f"eps={e}" for e in EPSS])
        for kp in bi:
            wr.writerow([8, kp] + [f"{bi[kp][str(e)]:.5f}" for e in EPSS])

# асимптота eps -> inf: sigma* = sqrt(B*)/(c dL0), B* = -ln Jt  =>  beta eps -> sqrt(B*)
if "beta_asymptote" not in res:
    out = {}
    for N in (4, 8, 16):
        Jt = (10 ** (-0.1) - 1.0 / N) * N / (N - 1)
        Bs = -math.log(Jt)
        out[str(N)] = dict(Bstar=Bs, beta_eps_asympt=math.sqrt(Bs),
                           numeric_kappa0p2={f"{e}": beta_point(N, 0.2, e) * e for e in (5.0, 20.0, 100.0)})
    res["beta_asymptote"] = out; save()

# ---------------------------------------------------------------- 2.3 единственность
if "uniqueness" not in res:
    u = {}
    for N in (2, 4, 8, 16, 64):
        lim = 10 * math.log10(N)
        row = dict(limit_dB=lim)
        sol = {}
        for G0 in [0.1, 1.0, 0.5 * lim, 0.9 * lim, 0.99 * lim, 0.999 * lim]:
            try:
                sol[f"{G0:.4f}"] = beta_point(N, 0.2, 0.0, G0)
            except Exception as ex:
                sol[f"{G0:.4f}"] = f"нет корня: {type(ex).__name__}"
        for G0 in [lim, 1.01 * lim, 1.5 * lim]:
            try:
                sol[f"{G0:.4f}"] = beta_point(N, 0.2, 0.0, G0)
            except Exception as ex:
                sol[f"{G0:.4f}"] = "нет корня на отрезке A in [1e-6, 1e4]"
        row["beta_kappa0.2"] = sol
        u[str(N)] = row
    # монотонность E[eta](A): точечная и интегральная; значения и минимальная разность
    lnA = np.linspace(math.log(1e-4), math.log(1e3), 120)
    mono = {}
    for kp in (0.2, 2.0, 10.0):
        Ev = np.array([1.0 / 8 + 7.0 / 8 * quad.J(math.exp(l), kp, 64) for l in lnA])
        mono[f"kappa={kp}"] = dict(max_diff=float(np.diff(Ev).max()), E_at_A_1000=float(Ev[-1]), E_at_A_0p0001=float(Ev[0]), floor_1_over_N=1 / 8)
    q = PairQuad(0.1, 0.5, K, "B", 20, 20)
    sg = np.exp(np.linspace(math.log(1e-5), math.log(30), 120))
    Ei = np.array([q.Eeta(s, 8) for s in sg])
    mono["интегральная кластер l=500 м"] = dict(max_diff=float(np.diff(Ei).max()), E_last=float(Ei[-1]), min_Q=float(q.Q.min()), frac_Q_zero=float(np.mean(q.Q < 1e-15)))
    u["monotonic"] = mono
    # взвешенные амплитуды: нижняя граница sum w^2 (эффективное число узлов)
    E = cluster_ens_xy(8, 0.1, 40000, 101)
    w = E["a"] / E["a"].sum(axis=1, keepdims=True)
    sw2 = (w ** 2).sum(axis=1)
    u["weighted_cluster"] = dict(mean_sum_w2=float(sw2.mean()), floor_dB=float(-10 * math.log10(sw2.mean())), N_eff=float(1 / sw2.mean()), floor_equal_dB=10 * math.log10(8))
    res["uniqueness"] = u; save()

# ---------------------------------------------------------------- 2.4 кластер с магистралью (80 -> 43 с), предварительно
if "cluster_delta" not in res:
    ell = 0.5; R = 0.1
    E = cluster_ens_xy(8, R, 40000, 101)
    tp = thetas_point(E, ell, K)
    ti, mn = thetas_integral(E, ell, K)
    tau = lambda s: tau_etsi(s)
    cd = {}
    for name, th in (("точечная", tp), ("интегральная B", ti)):
        for amp, a in (("веса", E["a"]), ("равные", None)):
            for L0 in (0.0, 1.0, 5.0, 20.0):
                for d in ((0.0,) if L0 == 0 else (0.005, 0.015, 0.03)):
                    s = sigma_star_delta(th, a, d * L0)
                    cd[f"{name}|{amp}|L0={L0}|d={d}"] = dict(sigma_mK=s * 1e3, tau_s=tau(s), tau_s_sigma_vtau=tau(s) / 2)
    # контроль: delta=0 совпадает с S1 (80,3 / 103,1 с)
    res["cluster_delta"] = cd; save()
    k0 = cd["точечная|веса|L0=0.0|d=0.0"]["tau_s"]; k1 = cd["точечная|веса|L0=5.0|d=0.015"]["tau_s"]
    i0 = cd["интегральная B|веса|L0=0.0|d=0.0"]["tau_s"]; i1 = cd["интегральная B|веса|L0=5.0|d=0.015"]["tau_s"]
res["time_s"] = time.time() - t0; save()
print("time", res["time_s"])
