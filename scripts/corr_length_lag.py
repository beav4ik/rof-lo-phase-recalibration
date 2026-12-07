# -*- coding: utf-8 -*-
"""Радиус корреляции, зависящий от лага. Оценки l(tau) по data/derived/spatial_difference.csv (коэффициенты корреляции
приращений rho_inc для пар станций: FMI Хельсинки, 28 пар на 3,2–28 км; SURFRAD–KCMI Бондвилл, 1 пара 8,3 км; Москва ISD, 20–70 км);
степенной закон l(tau); самосогласованный tau*: v tau / 2 = sigma*(l(tau)).
Структурная функция D(r, tau) = Var(dT_i - dT_j) по тем же рядам (r >= 3,2 км).
Требует corr_length_sensitivity.json (сначала corr_length_sensitivity.py). Время секунды.
Результат: corr_length_lag.json."""
import _bootstrap  # noqa: F401
import os, json, math
import numpy as np, pandas as pd
from scipy.optimize import minimize_scalar, brentq, curve_fit
from core_integral import *

OUT = "corr_length_lag.json"
from paths import DERIVED, find_result
DATA = str(DERIVED / "spatial_difference.csv")
d = pd.read_csv(DATA, encoding="utf-8-sig")
d["src"] = np.where(d.set.str.startswith("Хельс"), "Helsinki", np.where(d.set.str.startswith("Москва"), "Moscow", "Bondville"))
y = d[d.season == "год"]
res = {}


def fit_l(r, rho):
    f = lambda ll: float(np.sum((rho - np.exp(-r / math.exp(ll))) ** 2))
    o = minimize_scalar(f, bounds=(math.log(0.05), math.log(2000)), method="bounded")
    return math.exp(o.x), math.sqrt(o.fun / len(r))


rows = []
for (src, tau_s), g in y.groupby(["src", "tau_s"]):
    r, rho = g.r_km.values, g.rho_inc.values
    if len(r) == 1:
        l_, rm = r[0] / -math.log(max(rho[0], 1e-9)), float("nan")
    else:
        l_, rm = fit_l(r, rho)
    row = dict(src=src, tau_s=int(tau_s), n_pairs=len(r), r_min_km=float(r.min()), r_max_km=float(r.max()), rho_median=float(np.median(rho)), l_km=float(l_), rmse_rho=rm)
    if src == "Helsinki":
        try:
            p, _ = curve_fit(lambda rr, r0, ll: r0 * np.exp(-rr / ll), r, rho, p0=(0.9, l_), bounds=([0.05, 0.05], [1.5, 2000]))
            row["nugget_fit_rho0"], row["nugget_fit_l_km"] = float(p[0]), float(p[1])
            row["nugget_fit_rmse"] = float(np.sqrt(np.mean((rho - p[0] * np.exp(-r / p[1])) ** 2)))
        except Exception as e:
            row["nugget_fit_error"] = str(e)
    rows.append(row)
res["l_of_tau_fits"] = rows
print(pd.DataFrame(rows).round(3).to_string())

# степенной закон l(tau) = l1 * (tau/60 c)^b по точкам: Бондвилл 60-600 с и Хельсинки 600-10800 с
pts = [(r["tau_s"], r["l_km"]) for r in rows if (r["src"] == "Bondville" and r["tau_s"] <= 600) or (r["src"] == "Helsinki" and 600 <= r["tau_s"] <= 10800)]
tt, ll = np.log([p[0] / 60 for p in pts]), np.log([p[1] for p in pts])
b, a0 = np.polyfit(tt, ll, 1)
res["power_law_all_1min_3h"] = dict(l1_km=math.exp(a0), b=float(b), points=pts)
# узкие диапазоны для оценки неопределённости экстраполяции в область секунд – десятков секунд
pb = [(r["tau_s"], r["l_km"]) for r in rows if r["src"] == "Bondville" and r["tau_s"] <= 600]
bb, ab = np.polyfit(np.log([p[0] / 60 for p in pb]), np.log([p[1] for p in pb]), 1)
res["power_law_Bondville_1_10min"] = dict(l1_km=math.exp(ab), b=float(bb))
res["power_law_scenarios"] = {"S1_all_1min_3h": (math.exp(a0), float(b)), "S2_Bondville_1_10min": (math.exp(ab), float(bb)),
                              "S3_const_500m_reference": (0.5, 0.0), "S4_l1=0.5km_b=0.46 (нижняя: l(60 с)=500 м)": (0.5, float(bb)),
                              "S5_l(60 c)=2km_b=0.0 (постоянная 2 км)": (2.0, 0.0)}
print(res["power_law_all_1min_3h"], res["power_law_Bondville_1_10min"])

# самосогласованный tau*
ell_tab = json.load(open(find_result("corr_length_sensitivity.json"), encoding="utf-8"))
v = V_ETSI
def sigma_of_ell(scheme, model, ell):
    t = ell_tab[scheme]
    xs = np.array(sorted(float(k_) for k_ in t)); ys = np.array([t[f"{x}"][model] for x in xs])
    return float(np.exp(np.interp(math.log(ell), np.log(xs), np.log(ys)))) * 1e-3          # К
out = {}
for sc_name, (l1, bexp) in res["power_law_scenarios"].items():
    out[sc_name] = {}
    for scheme in ("cluster", "one_tier"):
        out[sc_name][scheme] = {}
        for model, mk in (("point", "point_mK"), ("integral_B", "integral_B_mK")):
            f = lambda lt: v * math.exp(lt) / 2 - sigma_of_ell(scheme, mk, min(max(l1 * (math.exp(lt) / 60) ** bexp, 0.1), 100.0))
            tau_s = math.exp(brentq(f, math.log(0.05), math.log(3000)))
            ell_at = min(max(l1 * (tau_s / 60) ** bexp, 0.1), 100.0)
            tau_const = tau_etsi(sigma_of_ell(scheme, mk, 0.5))
            out[sc_name][scheme][model] = dict(tau_star_s=tau_s, ell_at_tau_km=ell_at, tau_const_l500_s=tau_const, ratio_to_const=tau_s / tau_const)
res["self_consistent_tau"] = out
for k_, vv in out.items(): print(k_, {s: {m: (round(x["tau_star_s"], 2), round(x["ell_at_tau_km"], 2)) for m, x in z.items()} for s, z in vv.items()})

# структурная функция D(r, tau): медианы по бинам расстояния, Хельсинки, сезон «год»
h = y[y.src == "Helsinki"].copy()
h["rbin"] = pd.cut(h.r_km, [3, 6, 10, 15, 30])
D = h.groupby(["tau_s", "rbin"], observed=True).agg(n=("r_km", "count"), r_med=("r_km", "median"), D_diff_K2=("D_diff", "median"), rho=("rho_inc", "median")).reset_index()
D["rbin"] = D.rbin.astype(str)
res["structure_function_Helsinki_year"] = D.to_dict("records")
print(D.round(4).to_string())
res["data_gap"] = ("Минимальное расстояние между станциями 3,23 км (Хельсинки), у Бондвилла 8,3 км; по расстояниям 100–500 м и на глубине прокладки кабеля данных нет. "
                   "Минимальный лаг 1 мин (SURFRAD/ASOS) и 10 мин (FMI); для tau* порядка секунд – десятков секунд l(tau) – экстраполяция.")
dump(res, OUT)
