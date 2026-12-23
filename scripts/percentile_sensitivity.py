# -*- coding: utf-8 -*-
"""Интервалы tau*95 и tau* при других R, N, k и ell (п. 4.2 статьи): 100000 конфигураций, зерна 101 (кластер) и 11 (одноярусная),
интегральная модель (core_integral.py). Одноярусная схема при ell = 100 м считается отдельно (additional_checks.py small_ell).
Погрешность – бутстреп по конфигурациям (12 повторов). Запуск: python scripts/percentile_sensitivity.py
Выход: percentile_sensitivity.json в ZHRE_OUT, готовые варианты при повторном запуске пропускаются."""
import _bootstrap  # noqa: F401
import os, json, math, time
import numpy as np
from multiprocessing import Pool
from paths import OUT as OUT_DIR
from core_integral import C_PHI, V_ETSI, cluster_ens_xy, kmat_integral
from scipy.optimize import brentq
OUT = str(OUT_DIR / "percentile_sensitivity.json")

def qmat_from_K(K):
    d = np.einsum("nii->ni", K); return d[:, :, None] + d[:, None, :] - 2 * K
def part(a):
    E, ell, k = a; N = E["N"]; iu = np.triu_indices(N, 1)
    return qmat_from_K(kmat_integral(E, ell, k, "B"))[:, iu[0], iu[1]].astype(np.float64)
def solve(f): return math.exp(brentq(lambda x: f(math.exp(x)) - 1.0, math.log(1e-6), math.log(30.), xtol=1e-8))
def pair(q, w2, ww, idx=None):
    if idx is not None: q, w2, ww = q[idx], w2[idx], ww[idx]
    eta = lambda s: w2 + (ww * np.exp(-0.5 * (C_PHI * s) ** 2 * q)).sum(1)
    return (2 * solve(lambda s: float(np.percentile(-10 * np.log10(eta(s)), 95))) / V_ETSI,
            2 * solve(lambda s: -10 * math.log10(eta(s).mean())) / V_ETSI)
CASES = [("кластер", R, N, k, l, 100000, 101, True) for R, N, k, l in
         [(.1, 8, 1.4, .5), (.05, 8, 1.4, .5), (.2, 8, 1.4, .5), (.1, 4, 1.4, .5), (.1, 16, 1.4, .5), (.1, 8, 1.2, .5), (.1, 8, 2.0, .5),
          (.1, 8, 1.4, .1), (.1, 8, 1.4, .25), (.1, 8, 1.4, 1.), (.1, 8, 1.4, 2.)]]
CASES += [("кластер равные", R, 8, 1.4, l, 100000, 101, False) for R, l in [(.1, .5), (.05, .5), (.2, .5), (.1, .1), (.1, 2.)]]
CASES += [("одноярусная", 5., 8, 1.4, l, n, 11, False) for l, n in [(.5, 100000), (1., 100000), (2., 100000)]]
if __name__ == "__main__":
    res = json.load(open(OUT, encoding="utf-8")) if os.path.exists(OUT) else {}
    with Pool(6) as pool:
        for name, R, N, k, l, n, seed, amp in CASES:
            key = f"{name}|R={R*1000:.0f}|N={N}|k={k}|ell={l*1000:.0f}|n={n}"
            if key in res: continue
            t = time.time(); E = cluster_ens_xy(N, R, n, seed); ix = np.array_split(np.arange(n), 48)
            q = np.concatenate(pool.map(part, [(dict(r=E["r"][i], th=E["th"][i], N=N, n=len(i)), l, k) for i in ix], chunksize=1))
            a = E["a"] if amp else np.ones((n, N)); w = a / a.sum(1, keepdims=True); iu = np.triu_indices(N, 1)
            w2, ww = (w ** 2).sum(1), 2 * w[:, iu[0]] * w[:, iu[1]]
            t95, tm = pair(q, w2, ww); g = np.random.default_rng(5)
            b = np.array([pair(q, w2, ww, g.integers(0, n, n)) for _ in range(12 if N <= 8 else 6)]).std(0, ddof=1)
            res[key] = dict(tau95=t95, tau_mean=tm, sd95=b[0], sd_mean=b[1], gamma95=t95 / tm, sec=time.time() - t)
            json.dump(res, open(OUT, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
            print(f"{key:48s} tau95 {t95:8.3f}±{b[0]:.3f}  tau_ср {tm:8.3f}±{b[1]:.3f}  gamma {t95/tm:.3f}  {time.time()-t:.0f} с", flush=True)
