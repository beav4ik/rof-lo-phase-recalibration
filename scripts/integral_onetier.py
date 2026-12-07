# -*- coding: utf-8 -*-
"""Одноярусная схема (радиальные трассы из общей точки), интегральная модель по (5) статьи и (S4).
N = 8, G0 = 1 дБ, R = 5 км, l = 500 м, f = 136 ГГц, alpha = 39 пс/(км К), k = 1,4, равные амплитуды, критерий – средняя мощность E[eta];
sigma_T = v tau / 2, v = 0,5 °C/мин. Время несколько минут.
Результат после каждого блока сохраняется; при повторном запуске готовые блоки пропускаются (удалить ключ или файл для пересчёта).
Результат: integral_onetier.json."""
import _bootstrap  # noqa: F401
import os, json, time, math
import numpy as np
from core_integral import *
import core

OUT = "integral_onetier.json"
res = json.load(open(os.path.join(HERE, OUT), encoding="utf-8")) if os.path.exists(os.path.join(HERE, OUT)) else {}
def save(): dump(res, OUT)
tau = lambda s: tau_etsi(s)
N, R, ELL, K = 8, 5.0, 0.5, 1.4
t0 = time.time()

# 0. условия серии (фиксируются до счёта)
res["conditions"] = dict(N=N, G0_dB=1.0, R_km=R, ell_km=ELL, k=K, f_GHz=136, alpha_ps_per_kmK=39.0, v_K_per_min=0.5,
                         sigma_T="v tau/2", amplitudes="equal", criterion="power: -10 lg E[eta] = G0, E по положениям пары узлов (S4)",
                         geometry_primary="B: прямые лучи длиной L_i = k r_i (радиальная раскладка, растянутая в k раз)",
                         geometry_alt="A: длина кабеля L_i = k r_i, корреляция по хорде r_i", quad="Гаусс–Лежандр (u1,u2,theta), плотность 2u", c_phi=C_PHI)
save()

# 1. сходимость квадратуры по числу узлов (базовая точка, модель B, интегральная)
if "convergence" not in res:
    conv = {}
    for nu, nth in ((10, 10), (14, 14), (20, 20), (28, 28)):
        t1 = time.time()
        q = PairQuad(R, ELL, K, "B", nu, nth)
        conv[f"{nu}x{nth}"] = dict(sigma_mK=q.sigma_star(N) * 1e3, sigma_indep_mK=q.sigma_star(N, which="indep") * 1e3,
                                   sigma_full_mK=q.sigma_star(N, which="full") * 1e3, sec=time.time() - t1)
        print("conv", nu, conv[f"{nu}x{nth}"], flush=True)
    res["convergence"] = conv; save()
NU = 20

# 2. базовая точка: четыре модели
if "base" not in res:
    b = {}
    qpt = PairQuad(R, ELL, K, "B", NU, NU, kind="point")
    s_pt = qpt.sigma_star(N); b["point_PairQuad"] = dict(sigma_mK=s_pt * 1e3, tau_s=tau(s_pt))
    s_pt14 = sigma_star_point_quad14(R, ELL, N, K); b["point_quad14"] = dict(sigma_mK=s_pt14 * 1e3, tau_s=tau(s_pt14))
    qB = PairQuad(R, ELL, K, "B", NU, NU)
    s = qB.sigma_star(N); b["integral_B"] = dict(sigma_mK=s * 1e3, tau_s=tau(s))
    s = qB.sigma_star(N, which="indep"); b["integral_B_Kij0_exact_R5"] = dict(sigma_mK=s * 1e3, tau_s=tau(s))
    s = qB.sigma_star(N, which="full"); b["integral_B_full_corr"] = dict(sigma_mK=s * 1e3, tau_s=tau(s))
    s = sigma_asymptotic(R, ELL, N, K); b["asympt_Kij0"] = dict(sigma_mK=s * 1e3, tau_s=tau(s))
    qA = PairQuad(R, ELL, K, "A", NU, NU)
    s = qA.sigma_star(N); b["integral_A"] = dict(sigma_mK=s * 1e3, tau_s=tau(s))
    s = qA.sigma_star(N, which="indep"); b["integral_A_Kij0"] = dict(sigma_mK=s * 1e3, tau_s=tau(s))
    s = qA.sigma_star(N, which="full"); b["integral_A_full_corr"] = dict(sigma_mK=s * 1e3, tau_s=tau(s))
    # доля корреляционного члена: средние Kij/sqrt(Kii Kjj) по парам, средние Q
    W = qB.W
    b["mean_rho_eff_B"] = float(np.sum(W * qB.Kij / np.sqrt(qB.Kii * qB.Kjj)))
    b["mean_Kij_over_Kii_plus_Kjj_B"] = float(np.sum(W * qB.Kij) / np.sum(W * (qB.Kii + qB.Kjj)))
    b["mean_g_branch_B"] = float(np.sum(W * qB.Kii / qB.L1 ** 2))
    res["base"] = b; save()
    for k_, v in b.items(): print("base", k_, v, flush=True)

# 3. закон по R: sigma*(R), tau*(R), локальные наклоны d ln tau / d ln R
Rs = [0.1, 0.2, 0.5, 1.0, 2.0, 5.0, 10.0, 20.0]
res.setdefault("R_law", {})
for Rv in Rs:
    key = f"{Rv}"
    if key in res["R_law"]: continue
    t1 = time.time()
    row = {}
    qpt = PairQuad(Rv, ELL, K, "B", NU, NU, kind="point"); row["point"] = qpt.sigma_star(N) * 1e3
    qB = PairQuad(Rv, ELL, K, "B", NU, NU)
    row["integral_B"] = qB.sigma_star(N) * 1e3; row["B_Kij0"] = qB.sigma_star(N, which="indep") * 1e3; row["B_full"] = qB.sigma_star(N, which="full") * 1e3
    row["asympt"] = sigma_asymptotic(Rv, ELL, N, K) * 1e3
    qA = PairQuad(Rv, ELL, K, "A", NU, NU); row["integral_A"] = qA.sigma_star(N) * 1e3
    row["sec"] = time.time() - t1
    res["R_law"][key] = row; save()
    print("R", Rv, {k_: round(v, 4) for k_, v in row.items()}, flush=True)
# локальные наклоны
Rl = sorted(float(k_) for k_ in res["R_law"]); sl = {}
for name in ("point", "integral_B", "B_Kij0", "B_full", "asympt", "integral_A"):
    sig = [res["R_law"][f"{r}"][name] for r in Rl]
    sl[name] = {f"{Rl[i]}-{Rl[i+1]}": math.log(sig[i + 1] / sig[i]) / math.log(Rl[i + 1] / Rl[i]) for i in range(len(Rl) - 1)}  # наклон sigma* ~ tau* по R
res["R_law_local_slopes_dlnTau_dlnR"] = sl; save()

# 4. прямой Монте-Карло с полной ковариацией трасс N=8 (проверка квадратуры (S4)): равные амплитуды, критерий мощность
for mckey, n, seed in (("mc_check", 6000, 2026), ("mc_check_big", 24000, 77)):
    if mckey in res: continue
    rng = np.random.default_rng(seed)
    # положения узлов в круге радиуса R
    u = rng.random((n, N)); th = rng.random((n, N)) * 2 * np.pi
    r = R * np.sqrt(u)
    ang = th
    iu, ju = np.triu_indices(N, 1)
    L = K * r
    c = np.cos(ang[:, iu] - ang[:, ju])
    t1 = time.time()
    Qm = Q_pair(L[:, iu].ravel(), L[:, ju].ravel(), c.ravel(), ELL, "B")
    Kij = Qm[3].reshape(n, -1)
    Kmat = np.zeros((n, N, N))
    Kmat[:, iu, ju] = Kij; Kmat[:, ju, iu] = Kij
    Kmat[:, np.arange(N), np.arange(N)] = K_straight_exact(L, ELL)
    ev, evec = np.linalg.eigh(Kmat)
    ev = np.maximum(ev, 0)
    Lch = evec * np.sqrt(ev)[:, None, :]
    xi = rng.standard_normal((n, N))
    theta = np.einsum("nij,nj->ni", Lch, xi)              # км*К при sigma_T = 1 К
    z = theta / L   # эквивалентное «z»: phases() ожидает L*z*sigT
    def stat(sig):
        ph = C_PHI * theta * sig
        return -10 * math.log10(eta_inst(ph).mean())
    from scipy.optimize import brentq
    s_mc = math.exp(brentq(lambda ls: stat(math.exp(ls)) - 1.0, math.log(1e-4), math.log(1.0), xtol=1e-10))
    # бутстреп-погрешность sigma*
    ss = []
    for bsi in range(30):
        idx = rng.integers(0, n, n)
        f = lambda ls: -10 * math.log10(eta_inst(C_PHI * theta[idx] * math.exp(ls)).mean()) - 1.0
        ss.append(math.exp(brentq(f, math.log(1e-4), math.log(1.0), xtol=1e-9)))
    qB = PairQuad(R, ELL, K, "B", NU, NU)
    res[mckey] = dict(n=n, seed=seed, sigma_mc_mK=s_mc * 1e3, sigma_mc_boot_sd_mK=float(np.std(ss) * 1e3), tau_mc_s=tau(s_mc),
                           sigma_quad_mK=qB.sigma_star(N) * 1e3, rel_diff=s_mc / qB.sigma_star(N) - 1, sec=time.time() - t1)
    save(); print("mc_check", res[mckey], flush=True)
res["time_s"] = time.time() - t0; save()
print("time", res["time_s"])
