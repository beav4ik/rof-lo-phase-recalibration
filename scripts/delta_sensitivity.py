# -*- coding: utf-8 -*-
"""Чувствительность к delta (0; 0,5; 1,5; 3 %) и к отдельному параметру sigma_f (независимый дрейф волокон одного кабеля).
Ансамбль – кластер (кэш build_k_cache.py cluster). Готовые блоки пропускаются.
Результат: delta_sensitivity.json, delta_sensitivity.csv."""
import _bootstrap  # noqa: F401
import os, json, time, csv
import numpy as np
from core_integral import *
N0 = 8
OUT = "delta_sensitivity.json"
res = json.load(open(os.path.join(HERE, OUT), encoding="utf-8")) if os.path.exists(os.path.join(HERE, OUT)) else {}
save = lambda: dump(res, OUT)
c = np.load(f"{CACHE}/cluster.npz")
Wv = pair_weights(c["a"]); We = np.full(Wv.shape, 1.0 / N0 ** 2)
MOD = {"точечная": qmat_from_K(c["Kp"]), "интегральная": qmat_from_K(c["Ki"])}
WT = {"веса": Wv, "равные": We}


def rec(name, Q, W, sub, boot=True, **extra):
    if name in res: return
    r = conf_stats_boot(Q, W) if boot else dict(conf_stats(Q, W), n=int(Q.shape[0]))
    r.update(extra); res[name] = r; save()
    t = r["tau_power_s"]
    print(name, "nan (порог недостижим, пол %.2f дБ)" % r["floor_dB"] if t != t else f"{t:.3f} p95 {r['tau_p95_s']:.3f}", flush=True)
    return r


def csvdump():
    keys = ["name", "tau_power_s", "tau_power_s_sd", "tau_p95_s", "tau_p95_s_sd", "gamma_95", "frac_over", "sigma_power_mK", "floor_dB", "n"]
    with open(os.path.join(HERE, "delta_sensitivity.csv"), "w", encoding="utf-8", newline="") as fh:
        w = csv.writer(fh, delimiter=";"); w.writerow(keys)
        for k, v in res.items():
            if isinstance(v, dict) and "tau_power_s" in v: w.writerow([k] + [v.get(x, "") for x in keys[1:]])


if __name__ == "__main__":
    t0 = time.time()
    # (а) delta x L0
    for L0 in (5.0, 20.0):
        for dl in (0.0, 0.005, 0.015, 0.03):
            for mn, Q in MOD.items():
                for wn, W in WT.items():
                    if dl == 0 and L0 == 20.0: continue
                    Q2, W2 = prep_scenario(Q, W, dL0_km=dl * L0)
                    rec(f"δ|L0={L0:g}|δ={dl*100:g} %|{mn}|{wn}", Q2, W2, "5.3а", L0=L0, delta=dl)
    # (б) кривая по delta*L0
    for mn in ("точечная", "интегральная"):
        for dL in (0, 5, 10, 20, 40, 75, 150, 300, 600):
            Q2, W2 = prep_scenario(MOD[mn], Wv, dL0_km=dL * 1e-3)
            rec(f"кривая|δL0={dL} м|{mn}|веса", Q2, W2, "5.3б", boot=False, dL0_m=dL)
    # (в) sigma_f
    for L0 in (5.0, 20.0):
        for sf_mK in (0.25, 0.5, 1, 2, 3, 5, 10):
            for mn in ("точечная", "интегральная"):
                Q2, W2 = prep_scenario(MOD[mn], Wv, sigma_f=sf_mK * 1e-3, L0_km=L0)
                rec(f"σf|L0={L0:g}|σf={sf_mK} мК|{mn}|веса", Q2, W2, "5.3в", L0=L0, sigma_f_mK=sf_mK)
    Q2, W2 = prep_scenario(MOD["интегральная"], We, sigma_f=2e-3, L0_km=5.0)
    rec("σf|L0=5|σf=2 мК|интегральная|равные", Q2, W2, "5.3в", L0=5.0, sigma_f_mK=2)
    csvdump()
    r5 = res["σf|L0=5|σf=2 мК|интегральная|веса"]; r5b = res["σf|L0=5|σf=2 мК|точечная|веса"]
    print("всего", time.time() - t0, "с")
