# -*- coding: utf-8 -*-
"""Индексы Соболя для кластерной схемы. Выход модели y = ln tau*(ETSI 0,5 C/мин, SMF-28, порог 1 дБ, критерий -10 lg E[eta] (средняя мощность)).
Входы (единичный куб -> распределение):
  R_k   логарифмически-равномерное 50..200 м          N   равновероятно {4, 8, 16}
  k     равномерное 1,3..1,5                          L_corr логарифмически-равномерное 100..2000 м
  f     равномерное 126,5..145,5 ГГц                  h (разность высот узел–абонент) равномерное 3..20 м
  gamma равномерное 0,3..2 дБ/км                      w   амплитуды: равные / по бюджету радиолинии, равновероятно
  seed  «фиктивный» фактор – зерно Монте-Карло (оценка шума метода)
Индексы: первого порядка S1 (Saltelli 2010) и полные ST (Jansen 1999); схема Saltelli, квазислучайная последовательность Соболя (scipy, зерно 12345);
доверительные интервалы 95 % – бутстреп по строкам, 2000 повторов. Запуск: python scripts/sobol.py m n_real workers (результат sobol_power_m{m}_n{n}.json)"""
import _bootstrap  # noqa: F401
import sys, time, json, math, numpy as np
from multiprocessing import Pool
from core import *
from paths import OUT
from sensitivity_saltelli import saltelli_points, saltelli_indices

FACT = ["Rk", "N", "k", "Lc", "f", "h", "gamma", "w", "seed"]


def params(u):
    u = np.clip(u, 0, 1 - 1e-12)
    return dict(Rk=0.05 * 4 ** u[0], N=[4, 8, 16][int(u[1] * 3)], k=1.3 + 0.2 * u[2], Lc=0.1 * 20 ** u[3], f=(126.5 + 19 * u[4]) * 1e9,
                h=3 + 17 * u[5], gamma=0.3 + 1.7 * u[6], w=bool(u[7] >= 0.5), seed=1 + int(u[8] * 10000))


def model(u, n):
    p = params(u)
    from cluster import cluster_ens, cluster_sigma_star
    E = cluster_ens(p["N"], p["Rk"], p["Lc"], n, p["seed"], p["k"], p["h"], p["gamma"])
    return math.log(tau_etsi(cluster_sigma_star(E, "power", 1.0, p["w"], f=p["f"])))


def work(args):
    s, pts, n = args
    return s, np.array([model(u, n) for u in pts])


if __name__ == "__main__":
    m, n, W = int(sys.argv[1]), int(sys.argv[2]), int(sys.argv[3])
    D = len(FACT); P = saltelli_points(m, D)
    t0 = time.time(); CH = 200
    f = np.full(len(P), np.nan)
    with Pool(W) as pool:
        for s, v in pool.imap_unordered(work, [(s, P[s:s + CH], n) for s in range(0, len(P), CH)]):
            f[s:s + len(v)] = v
    r = saltelli_indices(f, m, D)
    out = dict(m=m, N_base=2 ** m, n_realizations=n, n_model_calls=len(P), seconds=time.time() - t0, factors=FACT, var_ln_tau=r["var"],
               sum_S1=float(np.sum(r["S1"])), **{k: [float(x) for x in r[k]] for k in ("S1", "ST", "S1_lo", "S1_hi", "ST_lo", "ST_hi")},
               tau_quantiles_s={q: float(np.exp(np.percentile(f[:2 ** (m + 1)], q))) for q in (5, 25, 50, 75, 95)})
    # аналитическая оценка вкладов f и k из дисперсий логарифмов (ln tau* содержит -ln f - ln k - ln Rk + ln beta(N,kappa))
    vf = np.var(np.log(126.5 + 19 * np.random.default_rng(1).random(10**6))); vk = np.var(np.log(1.3 + 0.2 * np.random.default_rng(2).random(10**6)))
    vR = (math.log(4)) ** 2 / 12
    out["analytic_var_share"] = dict(f=vf / r["var"], k=vk / r["var"], Rk=vR / r["var"])
    json.dump(out, open(OUT / f"sobol_power_m{m}_n{n}.json", "w", encoding="utf-8"), indent=1, ensure_ascii=False)
    print(f"m={m} n={n} calls={len(P)} {time.time()-t0:.0f} с, var={r['var']:.4f}, sumS1={np.sum(r['S1']):.3f}")
    for nm, a, b, lo, hi in zip(FACT, r["S1"], r["ST"], r["ST_lo"], r["ST_hi"]):
        print(f"{nm:6s} S1={a:7.4f} ST={b:7.4f} [{lo:.4f},{hi:.4f}]")
    print(out["analytic_var_share"], out["tau_quantiles_s"])
