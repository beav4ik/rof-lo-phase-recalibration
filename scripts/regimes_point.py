# -*- coding: utf-8 -*-
"""Табл. 4 статьи: допустимый интервал перекалибровки по режимам температуры (кластерная и одноярусная схемы), критерии «средняя мощность»
и «надёжность 95 %». Законы sigma_dT(tau) строятся по единицам разброса (станция-месяц, сезон) из data/derived/*.csv (laws.build_laws);
L_corr постоянна. Запуск: python scripts/regimes_point.py (результат regimes_point.json)."""
import _bootstrap  # noqa: F401
import json
import numpy as np, pandas as pd
import real_regimes as rr
from laws import build_laws, load_pooled, stats
from core import ALPHA_SMF, ALPHA_TS, tau_etsi, dump
from paths import DERIVED, scale
import gamma_margins as g

u120 = pd.read_csv(DERIVED / "sigma_units_120.csv", encoding="utf-8-sig")
units = pd.read_csv(DERIVED / "sigma_units.csv", encoding="utf-8-sig")
laws = build_laws(load_pooled(), units)
laws["кабель_120с"] = dict(units={u: dict(law=rr.TableLaw(gg.tau_s.values, gg.sigma_K.values)) for u, gg in u120.groupby("unit")})
regs = [("кабель_120с", "Воздушный кабель, tau_c=120 с"), ("кабель_732с", "Воздушный кабель, tau_c=730 с"),
        ("подземный_консервативный", "Подземный, консервативный грунт"), ("подземный_базовый", "Подземный, базовый грунт")]
Gs = {"single": g.build_single(8, 5.0, 0.5, scale(100000), 11), "cluster": g.build_cluster(8, 0.1, 0.5, scale(100000), 101)}
sig = {}
for name, G in Gs.items():
    sig[name] = dict(power=g.sigma_power(G), p95=g.sigma_pct(G, 95))
print({k: {a: b * 1e3 for a, b in v.items()} for k, v in sig.items()})
out = {"sigma_star_K_SMF28": sig}
for name in Gs:
    for crit in ("power", "p95"):
        for fn, fac in (("SMF-28", 1.0), ("термостаб.", ALPHA_SMF / ALPHA_TS)):
            s = sig[name][crit] * fac
            cell = {"ETSI_s": tau_etsi(s)}
            for key, label in regs:
                taus, exts = [], []
                for u, dct in laws[key]["units"].items():
                    t_c, e = rr.solve_interval(dct["law"], s); taus.append(t_c); exts.append(e)
                st = stats(taus); st["frac_extrapolated"] = float(np.mean(exts)); cell[label] = st
            out[f"{name}|{crit}|{fn}"] = cell
# отношение кластер / одноярусная (SMF-28, мощность) по медиане единиц
rat = {}
for key, label in regs:
    r = []
    for u, dct in laws[key]["units"].items():
        r.append(rr.solve_interval(dct["law"], sig["cluster"]["power"])[0] / rr.solve_interval(dct["law"], sig["single"]["power"])[0])
    rat[label] = float(np.median(r))
out["ratio_cluster_to_single_power_SMF28"] = rat
dump(out, "regimes_point.json")
def fmt(t): return f"{t:.1f} с" if t < 120 else (f"{t/60:.1f} мин" if t < 7200 else f"{t/3600:.2f} ч")
for k, v in out.items():
    if isinstance(v, dict) and "ETSI_s" in v:
        print(k, "ETSI", fmt(v["ETSI_s"]), "|", "; ".join(f"{l[-14:]}: {fmt(v[l]['median'])} ({fmt(v[l]['p05'])}-{fmt(v[l]['p95'])})" for _, l in regs))
print(rat)
