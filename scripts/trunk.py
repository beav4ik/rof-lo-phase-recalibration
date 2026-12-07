# -*- coding: utf-8 -*-
"""Магистраль (L0, delta) и коэффициент трассировки k для критерия «средняя мощность» и gamma_95 (кластер, R = 100 м, N = 8, ell = 500 м, веса по бюджету).
Запуск: python scripts/trunk.py (~2 мин; результат trunk.json)"""
import _bootstrap  # noqa: F401
import gamma_margins as g
from core import dump
from paths import scale
out = {}
for L0, d in ((1, .015), (5, .015), (20, .015), (5, .05), (20, .05)):
    G = g.build_cluster(8, 0.1, 0.5, scale(100000), 101, L0=L0, delta=d)
    r = g.row(G, ps=(95,))
    out[f"L0={L0}|delta={d}"] = dict(tau_power_s=r["tau_power_s"], tau_95_s=r["tau_95_s"], gamma_95=r["gamma_95"]); print(L0, d, out[f"L0={L0}|delta={d}"])
for k in (1.3, 1.4, 1.5):
    G = g.build_cluster(8, 0.1, 0.5, scale(100000), 101, k=k)
    r = g.row(G, ps=(95,))
    out[f"k={k}"] = dict(tau_power_s=r["tau_power_s"], tau_95_s=r["tau_95_s"], gamma_95=r["gamma_95"]); print(k, out[f"k={k}"])
dump(out, "trunk.json")
