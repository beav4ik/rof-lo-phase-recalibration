# -*- coding: utf-8 -*-
"""Сетка кластерной схемы, равные/взвешенные амплитуды, магистраль L0. Запуск: python scripts/cluster_grid_point.py (~3 мин; результаты cluster_grid_point.json, cluster_grid_point.csv)"""
import _bootstrap  # noqa: F401
import time, itertools, csv
from cluster import *
from paths import scale, OUT
t0 = time.time()
out = {"meta": dict(n=scale(40000), seed=101, k=1.4, f_GHz=136, alpha=ALPHA_SMF, h_rel_m=H_REL_M, gamma_dB_km=GAMMA_DB_KM, thr_dB=1.0,
                    note="tau* для ETSI 0,5 C/мин, SMF-28; для термостаб. волокна умножить на 39/3,7")}
rows = []
for Rk, N, Lc in itertools.product((0.05, 0.1, 0.2), (4, 8, 16), (0.1, 0.5, 2.0)):
    E = cluster_ens(N, Rk, Lc, scale(40000), 101)
    for w in (False, True):
        for crit in ("meandB", "power", "p95"):
            s = cluster_sigma_star(E, crit, 1.0, w)
            rows.append(dict(Rk_m=Rk * 1e3, N=N, Lc_m=Lc * 1e3, weighted=w, crit=crit, sigma_mK=s * 1e3, tau_etsi_s=tau_etsi(s)))
print("сетка", time.time() - t0)
with open(OUT / "cluster_grid_point.csv", "w", newline="", encoding="utf-8") as fh:
    wr = csv.DictWriter(fh, fieldnames=list(rows[0].keys())); wr.writeheader(); wr.writerows(rows)
out["grid"] = rows
# k_route 1.3 / 1.5 (базовая точка Rk=100 м, N=8, Lc=500 м)
kk = {}
for k in (1.3, 1.4, 1.5):
    E = cluster_ens(8, 0.1, 0.5, scale(40000), 101, k)
    kk[str(k)] = {w: tau_etsi(cluster_sigma_star(E, "meandB", 1.0, w == "weighted")) for w in ("equal", "weighted")}
out["k_route_base_point"] = kk
# высота и поглощение
hh = {}
for h in (3.0, 8.5, 20.0):
    for g in (0.3, 1.0, 2.0):
        E = cluster_ens(8, 0.1, 0.5, scale(40000), 101, 1.4, h, g)
        hh[f"h={h}|gamma={g}"] = tau_etsi(cluster_sigma_star(E, "meandB", 1.0, True))
out["height_gamma_base_point_tau_s"] = hh
# магистраль: общий дрейф не влияет; независимая доля delta
tr = {}
E = cluster_ens(8, 0.1, 0.5, scale(40000), 101)
base = cluster_sigma_star(E, "meandB", 1.0, True)
for L0 in (1, 5, 20):
    for d in (0.0, 0.015, 0.05):
        s_common = cluster_sigma_star(E, "meandB", 1.0, True, L0_km=L0, delta=d, common=True)
        s_nocommon = cluster_sigma_star(E, "meandB", 1.0, True, L0_km=L0, delta=d, common=False)
        tr[f"L0={L0}|delta={d}"] = dict(tau_with_common_s=tau_etsi(s_common), tau_without_common_s=tau_etsi(s_nocommon),
                                       tau_no_trunk_s=tau_etsi(base), ratio_to_no_trunk=s_common / base)
out["trunk"] = tr
# прямая проверка аналитики: общий фазовый сдвиг не меняет |sum a exp(j phi)|
ph = cluster_phases(E, 3e-3)
shift = np.random.default_rng(5).normal(size=(ph.shape[0], 1)) * 50
out["common_shift_check_max_abs_diff_eta"] = float(np.abs(eta_inst(ph, E["a"]) - eta_inst(ph + shift, E["a"])).max())
# эффективное число узлов и вклад ближайшего узла
a = E["a"]; p = a / a.sum(1, keepdims=True)
out["effective_N_weighted_mean"] = float(np.mean(1 / (p ** 2).sum(1)))
out["max_weight_mean"] = float(p.max(1).mean())
dd = E["d_km"] * 1e3
out["amplitude_spread_dB_median_max_over_min"] = float(np.median(20 * np.log10(a.max(1) / a.min(1))))
out["path_loss_range_m_median"] = [float(np.median(dd.min(1))), float(np.median(dd.max(1)))]
for key in ("k_route_base_point", "height_gamma_base_point_tau_s", "trunk", "common_shift_check_max_abs_diff_eta", "effective_N_weighted_mean",
            "max_weight_mean", "amplitude_spread_dB_median_max_over_min", "path_loss_range_m_median"):
    print(key, out[key])
dump(out, "cluster_grid_point.json")
import pandas as pd
df = pd.DataFrame(rows); df = df[df.crit == "meandB"]
print(df.pivot_table(index=["Rk_m", "Lc_m"], columns=["N", "weighted"], values="tau_etsi_s").round(1))
print("time", time.time() - t0)
