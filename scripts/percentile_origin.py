# -*- coding: utf-8 -*-
"""Происхождение процентилей потерь 0,24 и 2,26 дБ (разд. 2 статьи): ансамбль из criteria_check.py, ключ
percentiles_at_3.13mK_seed11 в criteria_check.json: core.ensemble(N=8, R=5 км, Lc=0,5 км, n=220000, seed=11, k=1,4)
(sensitivity_model.FastEnsemble: положения узлов равномерно в круге R, равные амплитуды, одна реализация поля на конфигурацию),
eta_inst(phases(L, z, 3,13 мК)); 5-й и 95-й процентили мгновенной потери -10 lg eta по всем 220000 парам (конфигурация, реализация поля) вместе.
Здесь результат воспроизводится и сравнивается с другими ансамблями (одноярусная схема, точечная модель). Требует кэш build_k_cache.py onetier.
Результат: percentile_origin.json."""
import _bootstrap  # noqa: F401
import numpy as np, math, sys, types
from core_integral import *
from core import ensemble, phases, eta_inst
from build_k_cache import CACHE, N0
res = {}
SIG = 3.13e-3
L, z = ensemble(8, 5.0, 0.5, 220000, 11, 1.4)
loss = -10 * np.log10(eta_inst(phases(L, z, SIG)))
pc = lambda a: dict(p05=float(np.percentile(a, 5)), p50=float(np.percentile(a, 50)), p95=float(np.percentile(a, 95)), mean=float(a.mean()))
res["joint_config_x_field_point_onetier_3.13mK_seed11_n220000"] = pc(loss) | dict(frac_over_1dB=float((loss > 1).mean()))
# 1) по конфигурациям при тепловом усреднении (8): -10 lg eta_bar, 100000 конфигураций, зерно 11 (как в gamma_margins.py)
o = np.load(f"{CACHE}/onetier.npz")
d = np.einsum("nii->ni", o["Kp"]); Q = d[:, :, None] + d[:, None, :] - 2 * o["Kp"]
eb = np.exp(-0.5 * (C_PHI * SIG) ** 2 * Q).sum(axis=(1, 2)) / N0 ** 2
lb = -10 * np.log10(eb)
res["by_config_thermal_average_point_onetier_3.13mK"] = pc(lb)
# 2) совместный ансамбль, интегральная модель, при её sigma* (8,42 мК), и по конфигурациям
Ki = o["Ki"][:100000]
ev, evec = np.linalg.eigh(Ki); X = evec * np.sqrt(np.maximum(ev, 0))[:, None, :]
xi = np.random.default_rng(31).standard_normal((100000, N0))
for name, s in (("3.13mK", SIG), ("8.42mK", 8.42e-3)):
    th = np.einsum("nir,nr->ni", X, xi)
    eta = eta_inst(C_PHI * s * th)
    lj = -10 * np.log10(eta)
    res[f"joint_integral_B_onetier_{name}"] = pc(lj) | dict(frac_over_1dB=float((lj > 1).mean()))
# 3) условный разброс по полю при ФИКСИРОВАННОЙ конфигурации (точечная модель, 3.13 мК): 5 типичных конфигураций, 20000 реализаций поля на каждую
Kp = o["Kp"]
cond = []
for i in np.random.default_rng(2).choice(100000, 5, replace=False):
    evp, evecp = np.linalg.eigh(Kp[i] + 1e-12 * np.eye(N0)); Xp = evecp * np.sqrt(np.maximum(evp, 0))
    xi = np.random.default_rng(900 + int(i)).standard_normal((20000, N0))
    lc = -10 * np.log10(eta_inst(C_PHI * SIG * xi @ Xp.T))
    cond.append(dict(cfg=int(i), loss_by_config_thermal=float(lb[i]), **pc(lc)))
res["conditional_on_config_point_3.13mK"] = cond
res["source"] = "criteria_check.py -> criteria_check.json[percentiles_at_3.13mK_seed11/14/15]; core.ensemble -> sensitivity_model.FastEnsemble"
dump(res, "percentile_origin.json")
for k, v in res.items(): print(k, v)
