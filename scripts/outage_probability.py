# -*- coding: utf-8 -*-
"""Pout(tau | G) = Pr{V_w > V0} по (S7)–(S8) и точность этого приближения (прямой МК по (7) статьи).
Для фиксированной конфигурации G: фазы phi = c theta, theta ~ N(0, sigma_T^2 K) (K – из build_k_cache.py), Sigma_phi = c^2 sigma_T^2 K.
V_w = phi^T (diag w - w w^T) phi = sigma_T^2 * sum_k lam_k xi_k^2, lam_k – собственные числа X^T (diag w - w w^T) X, X X^T = c^2 K.
Pout <= eps  <=>  sigma_T^2 <= V0 / q_{1-eps}(S), S = sum lam_k xi_k^2.  tau = 2 sigma_T / v.
Квантиль S – Монте-Карло по собственным числам (M = 5e5 общих нормальных выборок на конфигурацию, зерно фиксировано); для 5 типичных конфигураций M = 2e7.
Точный МК: eta = |sum w_i e^{j phi_i}|^2, Pout_точн = Pr{eta < 10^(-G0/10)}; sigma_eps^точн – корень по sigma_T при фиксированных xi.
Ансамбли – кэш build_k_cache.py (кластер: веса радиолинии, 100000 конфигураций, зерно 101; одноярусная: равные, 100000, зерно 11);
подвыборка NS = 3000 конфигураций (зерно 7).
Запуск: python scripts/outage_probability.py [cluster] [onetier]. Результат: outage_cluster.json, outage_onetier.json."""
import _bootstrap  # noqa: F401
import os, json, time, math
import numpy as np
from core_integral import *
from build_k_cache import CACHE, N0
from core_integral import qmat_from_K as Qmat, pair_weights as weights, loss_cfg

import sys as _s
OUT = "outage_%s.json" % (_s.argv[1] if len(_s.argv) > 1 else "all")
res = json.load(open(os.path.join(HERE, OUT), encoding="utf-8")) if os.path.exists(os.path.join(HERE, OUT)) else {}
def save(): dump(res, OUT)
G0 = 1.0; V0 = 1 - 10 ** (-G0 / 10); ETA0 = 10 ** (-G0 / 10)
NS = 3000; M_POP = 500000; M_TYP = 20000000; EPS = (0.05, 0.01)
tau_of = lambda s: 2 * s / V_ETSI


def factor(K):
    """X (n,N,r) с X X^T = c^2 K (sigma_T = 1 К)"""
    ev, evec = np.linalg.eigh(K)
    return C_PHI * evec * np.sqrt(np.maximum(ev, 0))[:, None, :]


def lam_hat(X, w):
    """собственные числа X^T (diag w - w w^T) X, (n,N)"""
    A = np.einsum("nir,ni,nis->nrs", X, w, X) - np.einsum("nir,ni->nr", X, w)[:, :, None] * np.einsum("nis,ni->ns", X, w)[:, None, :]
    return np.maximum(np.linalg.eigvalsh(A), 0.0)


def quantiles_S(lam, qs, M, seed):
    """квантили S = sum lam_k xi_k^2 для каждой конфигурации (общие xi для всех конфигураций при M <= 1e6; при больших M – блоками по 2e6)"""
    n, N = lam.shape
    out = np.empty((n, len(qs)))
    if M <= 1000000:
        xi2 = np.random.default_rng(seed).standard_normal((M, N)) ** 2
        ks = [int(q * M) for q in qs]
        for i in range(0, n, 25):
            sl = slice(i, min(n, i + 25))
            P = np.partition(xi2 @ lam[sl].T, ks, axis=0)
            out[sl] = np.stack([P[k] for k in ks], 1)
    else:
        for i in range(n):
            S = np.empty(M)
            for part in range(M // 2000000):
                x2 = np.random.default_rng(seed + 1000 * (i + 1) + part).standard_normal((2000000, N)) ** 2
                S[part * 2000000:(part + 1) * 2000000] = x2 @ lam[i]
            ks = [int(q * M) for q in qs]
            P = np.partition(S, ks)
            out[i] = [P[k] for k in ks]
    return out


def eta_exact(phi0, w, s):
    z = (w[None, :] * np.exp(1j * s * phi0)).sum(1)
    return z.real ** 2 + z.imag ** 2


def qq_S_gt(lam, thr, M=2000000, seed=77):
    x2 = np.random.default_rng(seed).standard_normal((M, lam.size)) ** 2
    return x2 @ lam > thr


def sigma_eps_exact(phi0, w, eps, s_guess):
    f = lambda s: float(np.mean(eta_exact(phi0, w, s) < ETA0)) - eps
    lo, hi = s_guess * 0.6, s_guess * 1.6
    while f(lo) > 0: lo *= 0.7
    while f(hi) < 0: hi *= 1.4
    return brentq(f, lo, hi, xtol=1e-8 * s_guess, rtol=1e-6)



def solve(f, lo=1e-6, hi=30.0):
    return math.exp(brentq(lambda ls: f(math.exp(ls)), math.log(lo), math.log(hi), xtol=1e-9, rtol=1e-10))


RU = {"cluster": "кластер", "onetier": "одноярусная"}


def set_up(scheme, model):
    if scheme == "cluster":
        c = np.load(f"{CACHE}/cluster.npz"); w_all = c["a"] / c["a"].sum(1, keepdims=True)
    else:
        c = np.load(f"{CACHE}/onetier.npz"); w_all = np.full(c["a"].shape, 1.0 / N0)
    K = c["Kp"] if model == "точечная" else c["Ki"]
    idx = np.random.default_rng(7).choice(K.shape[0], NS, replace=False)
    return K, w_all, idx


def sigma_power_all(K, w):
    Q = Qmat(K); W = w[:, :, None] * w[:, None, :]
    return solve(lambda s: -10 * math.log10(float(np.einsum("nij,nij->n", W, np.exp(-0.5 * (C_PHI * s) ** 2 * Q)).mean())) - G0)


if __name__ == "__main__":
    t00 = time.time()
    res["conditions"] = dict(N=8, G0_dB=1.0, V0=V0, eps=EPS, NS=NS, M_pop=M_POP, M_typ=M_TYP, ell_m=500, k=1.4, v_K_per_min=0.5, sigma_T="v tau/2",
                             note="tau_eps – по (S7)–(S8); *_exact – прямой МК по (7)")
    save()
    import sys
    for scheme in (sys.argv[1:] or ["cluster", "onetier"]):
        for model in ("точечная", "интегральная B"):
            key = f"{RU[scheme]}|{model}"
            if key in res and "typical" in res[key]: continue
            t0 = time.time()
            K, w_all, idx = set_up(scheme, model)
            sp_all = sigma_power_all(K, w_all)
            Ks, ws = K[idx], w_all[idx]
            X = factor(Ks)
            lam = lam_hat(X, ws)
            # контроль: E V_w = sigma^2 sum lam = sigma^2 * 0.5 sum w_i w_j Q_ij
            Q = Qmat(Ks); chk = float(np.abs(lam.sum(1) - 0.5 * np.einsum("ni,nij,nj->n", ws, (C_PHI ** 2) * Q, ws)).max())
            qs = (0.95, 0.99)
            qS = quantiles_S(lam, qs, M_POP, 99)
            sig = {e: np.sqrt(V0 / qS[:, j]) for j, e in enumerate(EPS)}
            tau = {e: tau_of(sig[e]) for e in EPS}
            pc = lambda a: dict(p05=float(np.percentile(a, 5)), p25=float(np.percentile(a, 25)), p50=float(np.percentile(a, 50)), p75=float(np.percentile(a, 75)), p95=float(np.percentile(a, 95)), min=float(a.min()), max=float(a.max()), mean=float(a.mean()))
            row = dict(sigma_power_mK=sp_all * 1e3, tau_power_s=tau_of(sp_all), chk_sum_lam=chk, n_sub=NS)
            for e in EPS:
                row[f"tau_eps{e}"] = pc(tau[e])
                row[f"frac_cfg_Pout_gt_eps{e}_at_sigma_power"] = float(np.mean(sig[e] < sp_all))   # доля конфигураций, где Pout(tau*) > eps
            # Pout по конфигурациям при sigma_power: Pr{S > V0/sigma^2}, МК по общим xi
            rng = np.random.default_rng(99); xi2 = rng.standard_normal((M_POP, N0)) ** 2
            pout_at = np.array([float(np.mean(xi2 @ lam[i] > V0 / sp_all ** 2)) for i in range(0, NS, 6)])
            row["Pout_at_sigma_power"] = pc(pout_at)
            # типичные конфигурации: квантили 5-25-50-75-95 % по sigma_0.05
            order = np.argsort(sig[0.05]); pos = [int(q * (NS - 1)) for q in (0.05, 0.25, 0.5, 0.75, 0.95)]
            typ = []
            for q, p in zip((5, 25, 50, 75, 95), pos):
                i = order[p]
                qq = quantiles_S(lam[i:i + 1], qs, M_TYP, 1234 + q)[0]
                d = dict(rank_pct=q, cfg=int(idx[i]), lam=lam[i].tolist(), w_max_over_min=float(ws[i].max() / ws[i].min()))
                rng = np.random.default_rng(555 + q)
                xi = rng.standard_normal((2000000, N0)); phi0 = xi @ X[i].T
                for j, e in enumerate(EPS):
                    s11 = math.sqrt(V0 / qq[j]); se = sigma_eps_exact(phi0, ws[i], e, s11)
                    d[f"tau_eps{e}_eig"] = tau_of(s11); d[f"tau_eps{e}_eig_Mpop"] = float(tau[e][i]); d[f"tau_eps{e}_exact"] = tau_of(se)
                    d[f"Pout_exact_at_tau_eig_eps{e}"] = float(np.mean(eta_exact(phi0, ws[i], s11) < ETA0))
                # Pr{1-eta > V0} против Pr{V_w > V0}: распределение V_w прямо по phi (контроль формулы собственных чисел)
                s_t = sp_all
                phi = s_t * phi0
                phb = (ws[i][None, :] * phi).sum(1)
                Vw = (ws[i][None, :] * (phi - phb[:, None]) ** 2).sum(1)
                d["at_sigma_power"] = dict(Pout_Vw_direct=float(np.mean(Vw > V0)), Pout_exact=float(np.mean(eta_exact(phi0, ws[i], s_t) < ETA0)),
                                           Pout_eigen=float(np.mean(qq_S_gt(lam[i], V0 / s_t ** 2))), mean_1_minus_eta=float(1 - eta_exact(phi0, ws[i], s_t).mean()), mean_Vw=float(Vw.mean()))
                typ.append(d)
            row["typical"] = typ
            # точность (S7) на 100 конфигурациях: отношение tau_exact / tau_eig
            sub = np.random.default_rng(3).choice(NS, 100, replace=False)
            rat = {e: [] for e in EPS}
            rng = np.random.default_rng(4242); xi = rng.standard_normal((200000, N0))
            for i in sub:
                phi0 = xi @ X[i].T
                for e in EPS:
                    s11 = sig[e][i]; se = sigma_eps_exact(phi0, ws[i], e, s11)
                    rat[e].append(se / s11)
            for e in EPS:
                a = np.array(rat[e]); row[f"eig_accuracy_eps{e}"] = dict(ratio_exact_over_eig_mean=float(a.mean()), sd=float(a.std(ddof=1)), min=float(a.min()), max=float(a.max()), n=100,
                                                                       sd_of_mean=float(a.std(ddof=1) / 10))
            row["sec"] = time.time() - t0
            res[key] = row; save()
            t = row[f"tau_eps0.05"]; t1 = row[f"tau_eps0.01"]
            print(key, f"tau_power {row['tau_power_s']:.3f}; tau_eps0.05 p5/p50/p95 {t['p05']:.3f}/{t['p50']:.3f}/{t['p95']:.3f}; eps0.01 {t1['p05']:.3f}/{t1['p50']:.3f}/{t1['p95']:.3f}; eig acc {row['eig_accuracy_eps0.05']['ratio_exact_over_eig_mean']:.3f}/{row['eig_accuracy_eps0.01']['ratio_exact_over_eig_mean']:.3f}; frac cfg Pout>0.05 at sigma* {row['frac_cfg_Pout_gt_eps0.05_at_sigma_power']:.3f}", flush=True)
    print("time", time.time() - t00)
