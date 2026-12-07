# -*- coding: utf-8 -*-
"""Табл. 4: интервалы по режимам температуры при sigma* интегральной модели B (по средней мощности и по 95-му процентилю потерь).
sigma* заданы константами из table4_scaling.json (результаты conf_percentiles.py и architectures.py); добавлена строка
«кластер, магистраль L0 = 5 км, delta = 1,5 %» и отношение кластер/одноярусная по p95.
Требует data/derived/{sigma_units.csv, sigma_units_120.csv, D_T_tau.csv}.
Вывод: regimes_integral.json и строки «СВЕРКА ... OK/РАСХОЖДЕНИЕ» с контрольными значениями."""
import _bootstrap  # noqa: F401
import os.path as op, json, sys, time
import numpy as np, pandas as pd

from paths import DERIVED, OUT, find_result
need = [DERIVED / "sigma_units.csv", DERIVED / "sigma_units_120.csv", DERIVED / "D_T_tau.csv"]
miss = [p for p in need if not p.exists()]
if miss:
    sys.exit("Нет файлов:\n  " + "\n  ".join(str(p) for p in miss) +
             "\nsigma_units*.csv получаются из сырых рядов (fetch_data.py, src/sigma_units.py), D_T_tau.csv – src/temperature_stats.py.")

import real_regimes as rr
from laws import build_laws, load_pooled, stats
from core import ALPHA_SMF, ALPHA_TS, tau_etsi, dump

S0 = json.load(open(find_result("table4_scaling.json"), encoding="utf-8"))
new = S0["sigma_star_new_mK_integralB"]
trunk = S0["sigma_star_new_mK_L0_5km_delta1p5"]
sig = {"single": {c: new[f"single|{c}"] / 1e3 for c in ("power", "p95")},
       "cluster": {c: new[f"cluster|{c}"] / 1e3 for c in ("power", "p95")},
       "cluster_L0_5km_d1p5": {c: trunk[f"cluster|{c}"] / 1e3 for c in ("power", "p95")}}
print("sigma*, мК:", {k: {a: round(b * 1e3, 4) for a, b in v.items()} for k, v in sig.items()})

t0 = time.time()
u120 = pd.read_csv(DERIVED / "sigma_units_120.csv", encoding="utf-8-sig")
units = pd.read_csv(DERIVED / "sigma_units.csv", encoding="utf-8-sig")
laws = build_laws(load_pooled(), units)
laws["кабель_120с"] = dict(units={u: dict(law=rr.TableLaw(gg.tau_s.values, gg.sigma_K.values)) for u, gg in u120.groupby("unit")})
regs = [("кабель_120с", "Воздушный кабель, tau_c=120 с"), ("кабель_732с", "Воздушный кабель, tau_c=730 с"),
        ("подземный_консервативный", "Подземный, консервативный грунт"), ("подземный_базовый", "Подземный, базовый грунт")]

out = {"meta": {"note": "Точный пересчёт табл. 4 по рядам температуры, sigma* интегральной модели B (константы из table4_scaling.json)",
                "script": "regimes_integral.py"}, "sigma_star_K_SMF28": sig}
for name in sig:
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
    print(f"  {name}: готово, {time.time() - t0:.0f} с", flush=True)

rat = {}
for crit in ("power", "p95"):
    rat[crit] = {}
    for key, label in regs:
        r = [rr.solve_interval(d["law"], sig["cluster"][crit])[0] / rr.solve_interval(d["law"], sig["single"][crit])[0]
             for d in laws[key]["units"].values()]
        rat[crit][label] = float(np.median(r))
out["ratio_cluster_to_single_SMF28"] = rat
p = dump(out, "regimes_integral.json")
print("Записано:", p)


def fmt(t): return f"{t:.1f} с" if t < 120 else (f"{t/60:.1f} мин" if t < 7200 else f"{t/3600:.2f} ч")


for k, v in out.items():
    if isinstance(v, dict) and "ETSI_s" in v:
        print(k, "ETSI", fmt(v["ETSI_s"]), "|", "; ".join(
            f"{l[-14:]}: {fmt(v[l]['median'])} ({fmt(v[l]['p05'])}-{fmt(v[l]['p95'])}), экстр. {v[l]['frac_extrapolated']:.0%}" for _, l in regs))
print("Отношение кластер/одноярусная (медиана единиц):", json.dumps(rat, ensure_ascii=False, indent=1))

# ---- сверка с контрольными значениями
print("\n==== СВЕРКА ====")
bad = 0


def chk(what, got, ref, tol):
    global bad
    ok = abs(got / ref - 1) <= tol
    bad += not ok
    print(f"СВЕРКА {what}: {got:.4g} / ожид. {ref:.4g} ({(got / ref - 1) * 100:+.2f} %, допуск {tol * 100:.0f} %) – {'OK' if ok else 'РАСХОЖДЕНИЕ'}")


chk("ETSI кластер power", out["cluster|power|SMF-28"]["ETSI_s"], 103.146, 0.001)
chk("ETSI кластер p95", out["cluster|p95|SMF-28"]["ETSI_s"], 80.436, 0.001)
chk("ETSI одноярусная power", out["single|power|SMF-28"]["ETSI_s"], 2.0205, 0.001)
chk("ETSI одноярусная p95", out["single|p95|SMF-28"]["ETSI_s"], 1.7972, 0.001)
chk("ETSI магистраль p95", out["cluster_L0_5km_d1p5|p95|SMF-28"]["ETSI_s"], 42.52, 0.002)

old_p = find_result("regimes_point.json")
if old_p.exists():
    old = json.load(open(old_p, encoding="utf-8"))
    sold = old["sigma_star_K_SMF28"]
    for name in ("cluster", "single"):
        for crit in ("power", "p95"):
            k = f"{name}|{crit}|SMF-28"
            for lab in ("Подземный, консервативный грунт", "Подземный, базовый грунт"):
                rel = (out[k][lab]["median"] / old[k][lab]["median"]) / (sig[name][crit] / sold[name][crit])
                chk(f"подземный {k} {lab[11:]} (отн. к sigma*new/old)", rel, 1.0, 0.01)
for name in ("cluster", "single"):
    for crit in ("power", "p95"):
        k = f"{name}|{crit}"
        for lab in ("Воздушный кабель, tau_c=120 с", "Воздушный кабель, tau_c=730 с"):
            chk(f"воздух {k} {lab[-9:]} против масштабирования", out[k + "|SMF-28"][lab]["median"],
                S0["new_table"][k]["cell"][lab]["median"], 0.05)
print(f"\nИтог: {'всё OK' if bad == 0 else f'расхождений: {bad} (воздух ±5 % – ожидаемо приближённое; остальное – сообщить)'}")
print(f"Время: {time.time() - t0:.0f} с. ГОТОВО")
