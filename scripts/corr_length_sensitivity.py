# -*- coding: utf-8 -*-
"""Чувствительность tau* к радиусу корреляции l = 100–2000 м (и расширение до 100 км для сценария l(tau)).
Одноярусная схема (R = 5 км) и кластер (R = 100 м); N = 8, равные амплитуды, критерий – средняя мощность, k = 1,4, G0 = 1 дБ.
Модели: точечная, интегральная B (основная), интегральная A. Время около 3 мин.
Результат: corr_length_sensitivity.json."""
import _bootstrap  # noqa: F401
import os, json, time, math
import numpy as np
from core_integral import *

OUT = "corr_length_sensitivity.json"
res = json.load(open(os.path.join(HERE, OUT), encoding="utf-8")) if os.path.exists(os.path.join(HERE, OUT)) else {}
def save(): dump(res, OUT)
tau = lambda s: tau_etsi(s)
K, N = 1.4, 8
ELLS = [0.1, 0.15, 0.2, 0.3, 0.5, 0.75, 1.0, 1.5, 2.0, 3.0, 5.0, 10.0, 20.0, 50.0, 100.0]
t0 = time.time()
res["conditions"] = dict(N=N, k=K, G0_dB=1.0, ells_km=ELLS, schemes={"one_tier": 5.0, "cluster": 0.1}, quad="20x20x20")
for name, Rv in (("one_tier", 5.0), ("cluster", 0.1)):
    res.setdefault(name, {})
    for ell in ELLS:
        key = f"{ell}"
        if key in res[name]: continue
        t1 = time.time()
        qp = PairQuad(Rv, ell, K, "B", 20, 20, kind="point")
        qB = PairQuad(Rv, ell, K, "B", 20, 20)
        qA = PairQuad(Rv, ell, K, "A", 20, 20)
        sp, sB, sA = qp.sigma_star(N), qB.sigma_star(N), qA.sigma_star(N)
        res[name][key] = dict(point_mK=sp * 1e3, integral_B_mK=sB * 1e3, integral_A_mK=sA * 1e3, B_Kij0_mK=qB.sigma_star(N, which="indep") * 1e3,
                              point_tau_s=tau(sp), integral_B_tau_s=tau(sB), integral_A_tau_s=tau(sA), sec=time.time() - t1)
        save(); print(name, ell, {k_: round(v, 3) for k_, v in res[name][key].items()}, flush=True)
# отношения максимум/минимум на l = 100-2000 м
sens = {}
for name in ("one_tier", "cluster"):
    rng_l = [e for e in ELLS if 0.1 - 1e-9 <= e <= 2.0 + 1e-9]
    sens[name] = {}
    for m in ("point_tau_s", "integral_B_tau_s", "integral_A_tau_s"):
        v = [res[name][f"{e}"][m] for e in rng_l]
        sens[name][m] = dict(tau_at_100m=res[name]["0.1"][m], tau_at_500m=res[name]["0.5"][m], tau_at_2000m=res[name]["2.0"][m], ratio_2000_over_100=v[-1] / v[0],
                             monotone=bool(all(np.diff(v) > 0)))
res["sensitivity_100_2000"] = sens
save()
c, o = sens["cluster"], sens["one_tier"]
res["time_s"] = time.time() - t0; save()
print(json.dumps(sens, ensure_ascii=False, indent=1)); print("time", res["time_s"])
