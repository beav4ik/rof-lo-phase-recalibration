# -*- coding: utf-8 -*-
"""Ненулевое среднее приращений температуры, одинаковое для всех трасс (п. 4.4 статьи): критическое СКО (второй момент)
sigma*(rho) при среднем m = rho*RMS, K = (s^2 - m^2)*Q, косинусный множитель cos(c*m*(L_i-L_j)). 20 000 конфигураций, 2 процесса.
Запуск: python scripts/mean_increment.py. Выход: mean_increment.json в ZHRE_OUT."""
import _bootstrap  # noqa: F401
import json, math
import numpy as np
from paths import OUT as OUT_DIR
def crit():
    from multiprocessing import Pool
    from scipy.optimize import brentq
    from additional_checks import ens, q_of, IU, C_PHI
    out = {}
    with Pool(2) as pool:
        for name, R, seed, amp in (("кластер95", .1, 101, True), ("одноярусная95", 5., 11, False)):
            E, w2, ww = ens(R, 20000, seed, amp); q = q_of(E, .5, 1.4, "B", pool); L = 1.4 * E["r"]; dL = L[:, IU[0]] - L[:, IU[1]]
            r = {}
            for rho in (0, .1, .2, .3, .4, .5, .6, .7, .8, .9, 1.):
                def loss(x):
                    s = math.exp(x)
                    e = w2 + (ww * np.exp(-.5 * (C_PHI * s) ** 2 * (1 - rho ** 2) * q) * np.cos(C_PHI * s * rho * dL)).sum(1)
                    return float(np.percentile(-10 * np.log10(np.maximum(e, 1e-12)), 95)) - 1
                xs = np.log(np.geomspace(.1, .6, 30)) if amp else np.log(np.geomspace(.003, .015, 30))
                v = [loss(x) for x in xs]; k = next(i for i, z in enumerate(v) if z > 0)
                r[f"{rho:g}"] = 1000 * math.exp(brentq(loss, xs[k - 1], xs[k], xtol=1e-8))
            out[name] = r; print(name, {a: round(b, 3) for a, b in r.items()}, flush=True)
    json.dump(out, open(OUT_DIR / "mean_increment.json", "w", encoding="utf8"), ensure_ascii=False, indent=1)
if __name__ == "__main__": crit()
