# -*- coding: utf-8 -*-
"""Кластер (радиальные трассы от развилки, R = 50/100/200 м): интегральная модель против точечной.
Часть А: равные амплитуды, критерий – средняя мощность, детерминированная квадратура, сетка N = 4, 8, 16; l = 100, 250, 500, 1000, 2000 м.
Часть Б: случайный абонент, амплитуды по бюджету радиолинии, критерии power / meandB / p95, 40000 реализаций, зерно 101;
точечная и интегральная модели считаются на одних и тех же положениях и одной нормальной выборке (парное сравнение).
Время 10–20 мин; результат сохраняется по блокам.
Результат: integral_cluster.json, integral_cluster_grid.csv."""
import _bootstrap  # noqa: F401
import os, json, time, math, csv, itertools
import numpy as np
from core_integral import *
from core import eta_inst, loss_stat
import cluster

OUT = "integral_cluster.json"
res = json.load(open(os.path.join(HERE, OUT), encoding="utf-8")) if os.path.exists(os.path.join(HERE, OUT)) else {}
def save(): dump(res, OUT)
tau = lambda s: tau_etsi(s)
K = 1.4
t0 = time.time()
res["conditions"] = dict(k=K, G0_dB=1.0, f_GHz=136, alpha=39.0, v_K_per_min=0.5, sigma_T="v tau/2",
                         partA="равные амплитуды, критерий power, квадратура 20x20x20; R=50,100,200 м; N=4,8,16; l=100,250,500,1000,2000 м",
                         partB="как в cluster_grid_point.py: R=100 м, N=8, абонент в круге, амплитуды 1/d·10^(-gamma d/20), h=8,5 м, gamma=1 дБ/км, n=40000, seed=101",
                         geometry="B: трассы – прямые лучи длиной k r_i от развилки (центр круга); также A", n_quad=20)
save()

# ---------------- часть А
ELLS = [0.1, 0.25, 0.5, 1.0, 2.0]
RS = [0.05, 0.1, 0.2]
NS = [4, 8, 16]
res.setdefault("A", {})
rows = []
for Rv, ell in itertools.product(RS, ELLS):
    key = f"R={Rv}|l={ell}"
    if key not in res["A"]:
        qp = PairQuad(Rv, ell, K, "B", 20, 20, kind="point")
        qB = PairQuad(Rv, ell, K, "B", 20, 20)
        qA = PairQuad(Rv, ell, K, "A", 20, 20)
        row = {}
        for N in NS:
            sp, sB, sA = qp.sigma_star(N), qB.sigma_star(N), qA.sigma_star(N)
            row[str(N)] = dict(point_mK=sp * 1e3, integral_B_mK=sB * 1e3, integral_A_mK=sA * 1e3, B_Kij0_mK=qB.sigma_star(N, which="indep") * 1e3,
                               B_full_mK=qB.sigma_star(N, which="full") * 1e3, point_tau_s=tau(sp), integral_B_tau_s=tau(sB), integral_A_tau_s=tau(sA),
                               ratio_B_over_point=sB / sp, ratio_A_over_point=sA / sp)
        row["mean_g_branch"] = float(np.sum(qB.W * qB.Kii / qB.L1 ** 2))
        row["g_at_Rk"] = float(g_func(K * Rv / ell))
        res["A"][key] = row; save()
        print(key, {N: round(row[str(N)]["ratio_B_over_point"], 3) for N in NS}, flush=True)
    for N in NS:
        r = res["A"][key][str(N)]
        rows.append(dict(R_m=Rv * 1e3, ell_m=ell * 1e3, N=N, **{k_: v for k_, v in r.items()}))
with open(os.path.join(HERE, "integral_cluster_grid.csv"), "w", newline="", encoding="utf-8") as fh:
    wr = csv.DictWriter(fh, fieldnames=list(rows[0].keys())); wr.writeheader(); wr.writerows(rows)
b8 = res["A"]["R=0.1|l=0.5"]["8"]


# ---------------- часть Б
def cluster_ens_xy(N, Rk, n, seed, h_m=cluster.H_REL_M, gamma=cluster.GAMMA_DB_KM):
    """тот же поток случайных чисел, что cluster.cluster_ens (u, th, ru, tu, затем нормальная выборка), с возвратом координат"""
    rng = np.random.default_rng(seed)
    u = rng.random((n, N)); th = rng.random((n, N)) * 2 * np.pi
    r = Rk * np.sqrt(u)
    x, y = r * np.cos(th), r * np.sin(th)
    ru = Rk * np.sqrt(rng.random(n)); tu = rng.random(n) * 2 * np.pi
    sx, sy = ru * np.cos(tu), ru * np.sin(tu)
    xi = rng.standard_normal((n, N))
    d_km = np.sqrt((x - sx[:, None]) ** 2 + (y - sy[:, None]) ** 2 + (h_m / 1000.0) ** 2)
    a = (1.0 / d_km) * 10 ** (-gamma * d_km / 20.0)
    return dict(r=r, th=th, x=x, y=y, xi=xi, a=a, N=N, n=n, dist=np.hypot(x[:, :, None] - x[:, None, :], y[:, :, None] - y[:, None, :]))


def thetas_point(E, ell):
    cov = np.exp(-E["dist"] / ell) + 1e-9 * np.eye(E["N"])
    z = np.einsum("nij,nj->ni", np.linalg.cholesky(cov), E["xi"])
    return K * E["r"] * z


def thetas_integral(E, ell, model="B"):
    N, n = E["N"], E["n"]
    iu, ju = np.triu_indices(N, 1)
    L = K * E["r"]
    c = np.cos(E["th"][:, iu] - E["th"][:, ju])
    Qm = Q_pair(L[:, iu].ravel(), L[:, ju].ravel(), c.ravel(), ell, model, K)
    Kij = Qm[3].reshape(n, -1)
    Kmat = np.zeros((n, N, N)); Kmat[:, iu, ju] = Kij; Kmat[:, ju, iu] = Kij
    Kii = K_straight_exact(L, ell) if model == "B" else K ** 2 * K_straight_exact(E["r"], ell)
    Kmat[:, np.arange(N), np.arange(N)] = Kii
    ev, evec = np.linalg.eigh(Kmat)
    mn = ev.min()
    ev = np.maximum(ev, 0)
    th = np.einsum("nij,nj->ni", evec * np.sqrt(ev)[:, None, :], E["xi"])
    return th, float(mn)


def sig_star(theta, a, crit, N, weighted):
    aa = a if weighted else None
    g = lambda ls: loss_stat(eta_inst(C_PHI * theta * math.exp(ls), aa), crit, N) - 1.0
    return math.exp(brentq(g, math.log(1e-5), math.log(10.0), xtol=1e-10, rtol=1e-12))


res.setdefault("B", {})
N, Rk, n, seed = 8, 0.1, 40000, 101
E = cluster_ens_xy(N, Rk, n, seed)
ref = cluster.cluster_ens(N, Rk, 0.5, n, seed, K)
# контроль: нормальная выборка идентична точечному ансамблю cluster.cluster_ens
chk = np.abs(thetas_point(E, 0.5) - K * ref["L"] / K * ref["z"]).max() if False else float(np.abs(thetas_point(E, 0.5) - ref["L"] * ref["z"]).max())
res["B_consistency_with_cluster_max_abs_diff"] = chk
assert chk < 1e-9, chk
for ell in (0.1, 0.25, 0.5, 1.0, 2.0):
    key = f"l={ell}"
    if key in res["B"]: continue
    t1 = time.time()
    tp = thetas_point(E, ell)
    ti, mineig = thetas_integral(E, ell, "B")
    tA, _ = thetas_integral(E, ell, "A")
    row = dict(min_eig_B=mineig)
    for w in (False, True):
        for crit in ("power", "meandB", "p95"):
            sp, sb, sa = (sig_star(t, E["a"], crit, N, w) for t in (tp, ti, tA))
            row[f"{'w' if w else 'eq'}|{crit}"] = dict(point_mK=sp * 1e3, integral_B_mK=sb * 1e3, integral_A_mK=sa * 1e3, point_tau_s=tau(sp),
                                                    integral_B_tau_s=tau(sb), integral_A_tau_s=tau(sa), ratio_B=sb / sp, ratio_A=sa / sp)
    # парный бутстреп погрешности отношения (взвешенные, power и p95), 24 повтора
    rng = np.random.default_rng(5)
    boot = {"power": [], "p95": []}
    for _ in range(24):
        idx = rng.integers(0, n, n)
        for crit in boot:
            boot[crit].append(sig_star(ti[idx], E["a"][idx], crit, N, True) / sig_star(tp[idx], E["a"][idx], crit, N, True))
    row["boot_ratio_B_sd"] = {c_: float(np.std(v)) for c_, v in boot.items()}
    row["sec"] = time.time() - t1
    res["B"][key] = row; save()
    print(key, {k_: round(v["ratio_B"], 3) for k_, v in row.items() if isinstance(v, dict) and "ratio_B" in v}, round(row["sec"]), flush=True)
    wp = row["w|power"]
res["time_s"] = time.time() - t0; save()
print("time", res["time_s"])
