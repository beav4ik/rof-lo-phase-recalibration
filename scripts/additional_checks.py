# -*- coding: utf-8 -*-
"""Дополнительные расчеты к пп. 3.4, 4.1–4.3, 4.5 статьи (интегральная модель, core_integral.py). Части:
layout – другая укладка кабеля (модель A), thresholds – пороги 0,5–3 дБ и порог с запасом на шум, limit – предел ell -> inf,
small_ell – одноярусная схема при ell = 100 м, large_ell – радиусы корреляции до 20 км, ensemble – независимый ансамбль,
calibration – порог ошибки калибровки, covariance – контроль взаимных ковариаций адаптивной квадратурой.
Запуск: python scripts/additional_checks.py <часть>, число процессов – переменная PROCS (по умолчанию 2)
Выход: additional_checks_<часть>.json в ZHRE_OUT."""
import _bootstrap  # noqa: F401
import sys, os, json, math, time
import numpy as np
from paths import OUT as OUT_DIR
from percentile_sensitivity import C_PHI, V_ETSI, cluster_ens_xy, kmat_integral, qmat_from_K
from multiprocessing import Pool
from scipy.optimize import brentq
N = 8; IU = np.triu_indices(N, 1)
def part(a):
    E, ell, k, model = a; return qmat_from_K(kmat_integral(E, ell, k, model))[:, IU[0], IU[1]]
def ens(R, n, seed, amp):
    E = cluster_ens_xy(N, R, n, seed); a = E["a"] if amp else np.ones((n, N)); w = a / a.sum(1, keepdims=True)
    return E, (w ** 2).sum(1), 2 * w[:, IU[0]] * w[:, IU[1]]
def q_of(E, ell, k=1.4, model="B", pool=None):
    n = E["n"]; ix = np.array_split(np.arange(n), 32)
    return np.concatenate(pool.map(part, [(dict(r=E["r"][i], th=E["th"][i], N=N, n=len(i)), ell, k, model) for i in ix], chunksize=1))
def tau(q, w2, ww, G=1.0, crit="p95"):
    eta = lambda s: w2 + (ww * np.exp(-0.5 * (C_PHI * s) ** 2 * q)).sum(1)
    L = (lambda s: float(np.percentile(-10 * np.log10(eta(s)), 95))) if crit == "p95" else (lambda s: -10 * math.log10(eta(s).mean()))
    return 2 * math.exp(brentq(lambda x: L(math.exp(x)) - G, math.log(1e-6), math.log(30.), xtol=1e-8)) / V_ETSI
SC = [("кластер", .1, 101, True), ("кластер равные", .1, 101, False), ("одноярусная", 5., 11, False)]
def main(what):
    out = {}; t0 = time.time(); OUTF = str(OUT_DIR / f"additional_checks_{what}.json")
    if os.path.exists(OUTF): print(what, "уже посчитано"); return
    with Pool(int(os.environ.get('PROCS', 2))) as pool:
        for name, R, seed, amp in SC:
            if what == "layout":
                E, w2, ww = ens(R, 100000 if R < 1 else 20000, seed, amp); q = q_of(E, .5, 1.4, "A", pool)
                out[name] = dict(tau95=tau(q, w2, ww), tau_mean=tau(q, w2, ww, crit="mean"))
            elif what == "thresholds" and name != "кластер равные":
                E, w2, ww = ens(R, 100000, seed, amp); q = q_of(E, .5, 1.4, "B", pool)
                out[name] = {str(G): tau(q, w2, ww, G) for G in (.5, 1., 2., 3., 1 - .0278)}
            elif what == "limit":
                E, w2, ww = ens(R, 100000, seed, amp); L = 1.4 * E["r"]; q = (L[:, IU[0]] - L[:, IU[1]]) ** 2
                out[name] = dict(tau95=tau(q, w2, ww), tau_mean=tau(q, w2, ww, crit="mean"))
            elif what == "small_ell" and name == "одноярусная":   # ell = 100 м: 3 группы по 2000 конфигураций, sd – по группам
                v = []
                for z in range(3):
                    E, w2, ww = ens(R, 2000, seed + z, amp); q = q_of(E, .1, 1.4, "B", pool); v.append((tau(q, w2, ww), tau(q, w2, ww, crit="mean")))
                v = np.array(v); out[name] = dict(tau95=v[:, 0].mean(), sd95=v[:, 0].std(ddof=1) / 3 ** .5, tau_mean=v[:, 1].mean(), группы=v.tolist())
            elif what == "large_ell" and name != "кластер равные":   # большие ell: 3, 5, 10, 20 км, 20 000 конфигураций
                E, w2, ww = ens(R, 20000, seed, amp)
                out[name] = {f"{l:g} км": tau(q_of(E, l, 1.4, "B", pool), w2, ww) for l in (.5, 2., 3., 5., 10., 20.)}
            elif what == "ensemble" and name != "кластер равные":
                E, w2, ww = ens(R, 100000 if R < 1 else 20000, 20261223 + seed, amp); q = q_of(E, .5, 1.4, "B", pool)
                out[name] = dict(tau95=tau(q, w2, ww), tau_mean=tau(q, w2, ww, crit="mean"))
    if what == "calibration":
        for name, R, seed, amp in SC:
            H = ens(R, 100000, seed, amp)[1]
            f = lambda s: float(np.percentile(-10 * np.log10(H + (1 - H) * math.exp(-s * s)), 95)) - 1
            out[name] = dict(порог_рад=brentq(f, .1, 2), H_среднее=float(H.mean()), H_p5=float(np.percentile(H, 5)), H_min=float(H.min()))
    if what == "covariance":
        from scipy.integrate import quad
        rng = np.random.default_rng(3); worst = {}
        for ell, Lm in ((.5, 7.), (.5, .14), (.1, 7.)):
            r = Lm / 1.4 * np.sqrt(rng.random((60, 2))); ang = np.r_[10 ** rng.uniform(-3, -.5, 40), rng.uniform(.3, math.pi, 20)]
            E = dict(r=r, th=np.c_[np.zeros(60), ang], N=2, n=60); K = kmat_integral(E, ell, 1.4, "B")[:, 0, 1]; L = 1.4 * r; e = []
            for i in range(60):
                c = math.cos(ang[i]); a, b = L[i]
                inner = lambda x: quad(lambda y: math.exp(-math.sqrt(max(x * x + y * y - 2 * x * y * c, 0)) / ell), 0, b,
                                       points=sorted({min(max(x * c, 0), b), min(x, b)}), epsabs=1e-12, epsrel=1e-10, limit=400)[0]
                e.append(abs(K[i] / quad(inner, 0, a, points=[min(b, a)], epsabs=1e-11, epsrel=1e-9, limit=400)[0] - 1))
            worst[f"ell={ell},Lmax={Lm}"] = dict(макс=max(e), макс_почти_параллельные=max(e[:40]), угол_мин=float(ang.min()))
        out = worst
    json.dump(out, open(OUTF, "w", encoding="utf8"), ensure_ascii=False, indent=1)
    print(what, f"{time.time()-t0:.0f} с", json.dumps(out, ensure_ascii=False))
if __name__ == "__main__": main(sys.argv[1])
