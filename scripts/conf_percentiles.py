# -*- coding: utf-8 -*-
"""95-й процентиль потери по конфигурациям и доля конфигураций, превышающих 1 дБ при sigma_T = sigma* по средней мощности.
Потеря конфигурации – по мощности, усреднённой по температурному полю при фиксированной конфигурации:
    eta_bar = sum_ij w_i w_j exp(-c^2 sigma^2 Q_ij / 2),  Q_ij = K_ii + K_jj - 2 K_ij (км^2), c = 2 pi f alpha.
sigma* – по средней по конфигурациям мощности (-10 lg mean eta_bar = 1 дБ); sigma_p – такое sigma, что p-й процентиль потери по конфигурациям равен 1 дБ.
tau = 2 sigma / v (sigma_T = v tau / 2), v = 0,5 К/мин. Ансамбли – из build_k_cache.py (сначала запустить его).
Статистическая погрешность – бутстреп по конфигурациям (16 повторов).
Результат: conf_percentiles.json."""
import _bootstrap  # noqa: F401
import os, json, time, math
import numpy as np
from core_integral import *
from build_k_cache import CACHE, K_point, ELL, K_ROUTE, N0

OUT = "conf_percentiles.json"
res = json.load(open(os.path.join(HERE, OUT), encoding="utf-8")) if os.path.exists(os.path.join(HERE, OUT)) else {}
def save(): dump(res, OUT)
G0 = 1.0
tau_of = lambda s: 2 * s / V_ETSI


def Qmat(K):
    d = np.einsum("nii->ni", K)
    return d[:, :, None] + d[:, None, :] - 2 * K


def loss_cfg(Q, W, s):
    return -10 * np.log10(np.einsum("nij,nij->n", W, np.exp(-0.5 * (C_PHI * s) ** 2 * Q)))


def solve(f, lo=1e-6, hi=30.0):
    return math.exp(brentq(lambda ls: f(math.exp(ls)), math.log(lo), math.log(hi), xtol=1e-9, rtol=1e-10))


def stats(Q, W, idx=None):
    if idx is not None: Q, W = Q[idx], W[idx]
    sp = solve(lambda s: -10 * math.log10(float(np.einsum("nij,nij->n", W, np.exp(-0.5 * (C_PHI * s) ** 2 * Q)).mean())) - G0)
    out = dict(sigma_power_mK=sp * 1e3, tau_power_s=tau_of(sp))
    for p in (90, 95, 99):
        s = solve(lambda s: float(np.percentile(loss_cfg(Q, W, s), p)) - G0)
        out[f"tau_p{p}_s"] = tau_of(s); out[f"gamma_{p}"] = s / sp
    L = loss_cfg(Q, W, sp)
    out["at_sigma_power"] = dict(frac_over=float(np.mean(L > G0)), p05=float(np.percentile(L, 5)), p50=float(np.percentile(L, 50)), p95=float(np.percentile(L, 95)), mean_dB=float(L.mean()))
    return out


def run(name, Q, W, nboot=16, seed=5):
    t = time.time()
    r = stats(Q, W)
    n = Q.shape[0]; rng = np.random.default_rng(seed)
    bs = [stats(Q, W, rng.integers(0, n, n)) for _ in range(nboot)]
    r["n"] = n
    for key in ("tau_power_s", "tau_p95_s", "gamma_95"):
        r[key + "_boot_sd"] = float(np.std([b[key] for b in bs], ddof=1))
    r["frac_over_boot_sd"] = float(np.std([b["at_sigma_power"]["frac_over"] for b in bs], ddof=1))
    r["sec"] = time.time() - t
    res[name] = r; save()
    a = r["at_sigma_power"]
    print(name, f"tau_power {r['tau_power_s']:.3f}+-{r['tau_power_s_boot_sd']:.3f}, tau_p95 {r['tau_p95_s']:.3f}, gamma95 {r['gamma_95']:.4f}, frac {a['frac_over']:.4f}+-{r['frac_over_boot_sd']:.4f}, p05/p50/p95 {a['p05']:.3f}/{a['p50']:.3f}/{a['p95']:.3f}", flush=True)
    return r


def weights(a):
    w = a / a.sum(axis=1, keepdims=True)
    return w[:, :, None] * w[:, None, :]


res["conditions"] = dict(N=8, G0_dB=1.0, f_GHz=136, alpha=39.0, k=K_ROUTE, ell_m=500, v_K_per_min=0.5, sigma_T="v tau/2", boot=16,
                         cluster="R=100 м, 100000 конфигураций, зерно 101; веса радиолинии и равные", onetier="R=5 км, равные амплитуды, 100000, зерно 11")
save()
if __name__ == "__main__":
    c = np.load(f"{CACHE}/cluster.npz")
    Wc = weights(c["a"]); We = np.full(Wc.shape, 1.0 / N0 ** 2)
    for mname, K in (("точечная", c["Kp"]), ("интегральная B", c["Ki"])):
        Q = Qmat(K)
        for wn, W in (("веса", Wc), ("равные", We)):
            key = f"кластер|{wn}|{mname}"
            if key not in res: run(key, Q, W)
    if os.path.exists(f"{CACHE}/onetier.npz"):
        o = np.load(f"{CACHE}/onetier.npz")
        W = np.full(o["Kp"].shape, 1.0 / N0 ** 2)
        for mname, K in (("точечная", o["Kp"]), ("интегральная B", o["Ki"])):
            key = f"одноярусная|равные|{mname}|n100000"
            if key not in res: run(key, Qmat(K), W)
    else:
        print("нет кэша onetier – запустить позже (прогон продолжит с места)")
