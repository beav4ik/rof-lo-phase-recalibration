# -*- coding: utf-8 -*-
"""Табл. 4: пересчёт интервалов по режимам температуры под интегральную модель дрейфа и 95-й процентиль потерь
масштабированием по sigma*.

Интервал по режиму – решение sigma_T(tau) = sigma*. Для каждой единицы разброса (станция-месяц, сезон) tau_u(sigma*) –
монотонная функция sigma*, поэтому любая статистика по единицам (медиана, квантили, min, max) – функция одного числа sigma*.
Значения статистик при других sigma* берутся из результатов точечной модели и пересчёта по единицам:
  results/regimes_point.json            (одноярусная схема и кластер, power и p95, SMF-28 и термостабилизированное волокно)
  results/cluster_regimes_point.json    (кластер: R_k = 50/100/200 м, равные амплитуды, L0 = 5 км, delta = 1,5 %)
  results/regimes_units_tau732.json     (одноярусная, пороги 1 и 0,5 дБ, по единицам для tau_c = 732 с и подземного кабеля)
  results/regimes_units_tau120.json     (то же для tau_c = 120 с)
Подземный кабель: sigma = k*tau, tau_u = sigma*/k_u, масштабирование точное для каждой из 32 единиц. Воздушный кабель:
логарифмическая интерполяция между соседними посчитанными точками (основной вариант); погрешность оценивается по двум другим способам.
Точный пересчёт по рядам температуры – regimes_integral.py. Запуск без Монте-Карло, секунды.
Читает conf_percentiles.json и architectures.json. Результат: table4_scaling.json."""
from __future__ import annotations
import _bootstrap  # noqa: F401
import json, math
from pathlib import Path
import numpy as np


from paths import find_result, OUT
V_ETSI = 0.5 / 60.0                       # К/с
MK_PER_S = V_ETSI / 2.0 * 1e3             # sigma [мК] = tau_ETSI [с] * MK_PER_S
ALPHA_RATIO = 39.0 / 3.7                  # SMF-28 / термостаб.
TAU_TABLE_MAX = 3600.0                    # воздушный кабель: правый край таблицы sigma_dT(tau)
TAU_UND_MAX = 86400.0                     # подземный: правый край линейного закона

REG = [("Воздушный кабель, tau_c=120 с", "air120"), ("Воздушный кабель, tau_c=730 с", "air730"),
       ("Подземный, консервативный грунт", "und_cons"), ("Подземный, базовый грунт", "und_base")]
STATS = ("median", "p05", "p95", "min", "max")


def stats_of(v):
    v = np.asarray(v, float)
    return dict(median=float(np.median(v)), p05=float(np.percentile(v, 5)), p95=float(np.percentile(v, 95)),
                min=float(v.min()), max=float(v.max()), n=int(len(v)))


# ----------------------------------------------------------------------------- старые и новые sigma*
RPT = json.load(open(find_result("regimes_point.json"), encoding="utf-8"))
RCL = json.load(open(find_result("cluster_regimes_point.json"), encoding="utf-8"))
S3 = json.load(open(find_result("conf_percentiles.json"), encoding="utf-8"))
S4 = json.load(open(find_result("architectures.json"), encoding="utf-8"))
J27 = json.load(open(find_result("regimes_units_tau732.json"), encoding="utf-8"))
J120 = json.load(open(find_result("regimes_units_tau120.json"), encoding="utf-8"))

s_old = {("single", "power"): RPT["sigma_star_K_SMF28"]["single"]["power"] * 1e3,
         ("single", "p95"): RPT["sigma_star_K_SMF28"]["single"]["p95"] * 1e3,
         ("cluster", "power"): RPT["sigma_star_K_SMF28"]["cluster"]["power"] * 1e3,
         ("cluster", "p95"): RPT["sigma_star_K_SMF28"]["cluster"]["p95"] * 1e3}
# новые: conf_percentiles.json, интегральная модель B; p95 - sigma = tau_p95 * v/2 (tau_p95 - там же)
kc, ko = "кластер|веса|интегральная B", "одноярусная|равные|интегральная B|n100000"
s_new = {("cluster", "power"): S3[kc]["sigma_power_mK"], ("cluster", "p95"): S3[kc]["tau_p95_s"] * MK_PER_S,
         ("single", "power"): S3[ko]["sigma_power_mK"], ("single", "p95"): S3[ko]["tau_p95_s"] * MK_PER_S}
s_new_point = {("cluster", "power"): S3["кластер|веса|точечная"]["sigma_power_mK"],
               ("cluster", "p95"): S3["кластер|веса|точечная"]["tau_p95_s"] * MK_PER_S}
# вариант с магистралью L0 = 5 км, delta = 1,5 % (Б1, architectures.json; интегральная, веса)
kb = "Б1 L0=5|δ=1,5 %|интегральная|веса"
s_new_delta = {("cluster", "power"): S4[kb]["sigma_power_mK"], ("cluster", "p95"): S4[kb]["tau_p95_s"] * MK_PER_S}

# ----------------------------------------------------------------------------- таблицы точек (sigma_mK, статистики)
def pts_from_cell(cell, sigma_mK, frac_key="frac_extrapolated"):
    return {lab: dict(sigma=sigma_mK, **{s: cell[lab][s] for s in STATS}, frac=cell[lab].get(frac_key, 0.0))
            for _, lab in [(None, l) for l, _ in REG]}

points = {"single": [], "cluster": []}      # каждая точка: dict(src, fiber, sigma, regs{label: stats})
def add(group, src, fiber, sigma, cell):
    points[group].append(dict(src=src, fiber=fiber, sigma=sigma, cell=cell))

for grp in ("single", "cluster"):
    for crit in ("power", "p95"):
        for fn, fac in (("SMF-28", 1.0), ("термостаб.", ALPHA_RATIO)):
            cell = RPT[f"{grp}|{crit}|{fn}"]
            add(grp, f"point {grp}|{crit}", fn, cell["ETSI_s"] * MK_PER_S, cell)
for key in RCL:
    if key == "sigma_star_K_SMF28":
        continue
    nm, fn = key.split("|")
    grp = "single" if nm.startswith("одноярусная") else "cluster"
    add(grp, f"cluster_point {nm}", fn, RCL[key]["ETSI_s"] * MK_PER_S, RCL[key])
# 10-27: одноярусная, порог 0,5 дБ (sigma = 2,217 / 23,37 мК) - только tau_c=120 и 732
for fk, fn in (("SMF-28|0.5", "SMF-28"), ("Термостабилизированное|0.5", "термостаб.")):
    cell = {"Воздушный кабель, tau_c=120 с": J120["intervals"]["кабель_120с"][fk]["units_main"],
            "Воздушный кабель, tau_c=730 с": J27["intervals"]["кабель_732с"][fk]["units_main"]}
    cell = {k: dict(v, frac_extrapolated=0.0) for k, v in cell.items()}
    sg = J27["sigma_star_mK"][fk][("0.5")]
    add("single", "10-27 порог 0,5 дБ", fn, sg, cell)


def air_curve(group, label, stat, fibers=("SMF-28",), exclude_sigma=None):
    """Точки (ln sigma, ln tau) для воздушного режима; только точки без экстраполяции закона (frac = 0)."""
    xs, ys = [], []
    for p in points[group]:
        if p["fiber"] not in fibers or label not in p["cell"]:
            continue
        c = p["cell"][label]
        if c.get("frac_extrapolated", 0.0) > 0.0:
            continue
        if exclude_sigma is not None and abs(p["sigma"] - exclude_sigma) / exclude_sigma < 1e-6:
            continue
        xs.append(math.log(p["sigma"])); ys.append(math.log(c[stat]))
    o = np.argsort(xs)
    x, y = np.array(xs)[o], np.array(ys)[o]
    # дубликаты по sigma (одна и та же точка из cluster_regimes_point и regimes_units) - усреднить
    ux = np.unique(np.round(x, 9))
    uy = np.array([y[np.abs(x - u) < 1e-8].mean() for u in ux])
    return ux, uy


def interp3(ux, uy, sig):
    """Три оценки ln tau при sigma = sig: (A) линейная в log-log между соседними точками (основная; за краем -
    наклон крайней пары); (B) квадратичная по 4 ближайшим точкам; (C) постоянный показатель по двум ближайшим точкам
    с одной стороны (если есть) - иначе по ближайшей паре."""
    x = math.log(sig)
    def lin(i, j):
        return uy[i] + (uy[j] - uy[i]) / (ux[j] - ux[i]) * (x - ux[i])
    n = len(ux)
    k = int(np.searchsorted(ux, x))
    if k == 0: ia, ib = 0, 1
    elif k >= n: ia, ib = n - 2, n - 1
    else: ia, ib = k - 1, k
    A = lin(ia, ib)
    idx = np.argsort(np.abs(ux - x))[:4]
    idx = np.sort(idx)
    B = float(np.polyval(np.polyfit(ux[idx], uy[idx], 2), x)) if len(idx) >= 3 else A
    # C: показатель по паре, которая НЕ является ближайшей парой с обеих сторон: берём пару левее (если есть), иначе правее
    if ia >= 1: C = lin(ia - 1, ia)
    elif ib + 1 < n: C = lin(ib, ib + 1)
    else: C = A
    return float(A), float(B), float(C)


# ----------------------------------------------------------------------------- подземный: точное масштабирование по единицам
und_units = {}
for key, lab in (("подземный_консервативный", "Подземный, консервативный грунт"), ("подземный_базовый", "Подземный, базовый грунт")):
    raw = J27["intervals"][key]["SMF-28|1.0"]["units_raw"]
    sg = J27["sigma_star_mK"]["SMF-28|1.0"]["0.5"]
    und_units[lab] = {u: t / sg for u, t in raw.items()}      # tau_u / sigma [с/мК] (закон линейный)
check_und = {}
for lab, d in und_units.items():                              # контроль: воспроизведение regimes_point по единицам
    for grp in ("single", "cluster"):
        for crit in ("power", "p95"):
            old = RPT[f"{grp}|{crit}|SMF-28"][lab]
            mine = stats_of([c * s_old[(grp, crit)] for c in d.values()])
            check_und[f"{grp}|{crit}|{lab}"] = max(abs(mine[s] / old[s] - 1) for s in STATS)

def und_stats(lab, sigma_mK, ts=False):
    k = sigma_mK * (ALPHA_RATIO if ts else 1.0)
    taus = [c * k for c in und_units[lab].values()]
    st = stats_of(taus)
    st["frac_extrapolated"] = float(np.mean([t > TAU_UND_MAX for t in taus]))
    return st


# ----------------------------------------------------------------------------- расчёт новых значений
def new_cell(group, sigma, sigma_old_ref=None):
    """Статистики по четырём режимам при заданном sigma* (мК). Возврат: {label: {stat..., err_rel, frac}}."""
    out = {}
    for lab, short in REG:
        if short.startswith("und"):
            out[lab] = und_stats(lab, sigma); out[lab]["err_rel"] = 0.0; out[lab]["method"] = "точно (линейный закон)"
            continue
        cell = {}; errs = []
        for st in STATS:
            ux, uy = air_curve(group, lab, st)
            A, B, C = interp3(ux, uy, sigma)
            cell[st] = math.exp(A)
            errs.append(max(abs(math.exp(B) / math.exp(A) - 1), abs(math.exp(C) / math.exp(A) - 1)))
        cell["n"] = 16
        cell["err_rel"] = max(errs)
        # экстраполяция закона: единица выходит за правый край таблицы (3600 с), если её tau > 3600; max - верхняя оценка
        cell["frac_extrapolated"] = 0.0 if cell["max"] < TAU_TABLE_MAX else None
        cell["method"] = "лог-лог интерполяция по старым прогонам"
        out[lab] = cell
    return out

new = {}
for key, sg in s_new.items():
    new[f"{key[0]}|{key[1]}"] = dict(sigma_mK=sg, cell=new_cell(key[0], sg))
new_delta = {f"cluster|{k[1]}": dict(sigma_mK=v, cell=new_cell("cluster", v)) for k, v in s_new_delta.items() if k[0] == "cluster"}

# ----------------------------------------------------------------------------- проверка метода на старых данных
# (1) leave-one-out: убираем точку sigma* и предсказываем её по остальным точкам группы (только воздух, SMF-28)
loo = []
for group in ("single", "cluster"):
    for p in points[group]:
        if p["fiber"] != "SMF-28":
            continue
        for lab, short in REG[:2]:
            if lab not in p["cell"] or p["cell"][lab].get("frac_extrapolated", 0) > 0:
                continue
            for st in STATS:
                ux, uy = air_curve(group, lab, st, exclude_sigma=p["sigma"])
                if len(ux) < 3:
                    continue
                A, B, C = interp3(ux, uy, p["sigma"])
                inside = ux[0] <= math.log(p["sigma"]) <= ux[-1]
                loo.append(dict(group=group, src=p["src"], sigma=p["sigma"], regime=short, stat=st, inside=bool(inside),
                                err=math.exp(A) / p["cell"][lab][st] - 1))
loo_in = [abs(r["err"]) for r in loo if r["inside"]]
loo_out = [abs(r["err"]) for r in loo if not r["inside"]]
# (2) прямая проверка: прежний p95 из old power тем же масштабированием, tau_p95 = tau_power*(s95/spow)^(1/p),
#     показатель 1/p = d ln tau / d ln sigma: (a) по двум ближайшим точкам группы без target, (b) по паре single power SMF - TS power
direct = {}
for group in ("single", "cluster"):
    sp, s95 = s_old[(group, "power")], s_old[(group, "p95")]
    for lab, short in REG:
        row = {}
        for st in STATS:
            t_pow = RPT[f"{group}|power|SMF-28"][lab][st]; t_95 = RPT[f"{group}|p95|SMF-28"][lab][st]
            if short.startswith("und"):
                pred = t_pow * (s95 / sp)
                row[st] = dict(pred=pred, true=t_95, err=pred / t_95 - 1, one_over_p=1.0)
                continue
            # (a) показатель по соседней паре точек группы, исключая target (p95 SMF)
            ux, uy = air_curve(group, lab, st, exclude_sigma=s95)
            x0 = math.log(sp)
            k = int(np.argsort(np.abs(ux - x0))[0])
            nb = [j for j in np.argsort(np.abs(ux - x0)) if j != k][0]
            e_loc = (uy[nb] - uy[k]) / (ux[nb] - ux[k])
            pred_a = t_pow * (s95 / sp) ** e_loc
            # (b) показатель по паре SMF power - термостаб. power (разница sigma в 10,5 раза) той же группы
            t_ts = RPT[f"{group}|power|термостаб."][lab][st]
            fr_ts = RPT[f"{group}|power|термостаб."][lab]["frac_extrapolated"]
            e_ts = math.log(t_ts / t_pow) / math.log(ALPHA_RATIO) if fr_ts == 0 else None
            pred_b = t_pow * (s95 / sp) ** e_ts if e_ts is not None else None
            # (c) один постоянный показатель по паре «одноярусная power - кластер power» (sigma различаются в ~105 раз)
            t_s = RPT["single|power|SMF-28"][lab][st]; t_c = RPT["cluster|power|SMF-28"][lab][st]
            e_wide = math.log(t_c / t_s) / math.log(s_old[("cluster", "power")] / s_old[("single", "power")])
            pred_c = t_pow * (s95 / sp) ** e_wide
            row[st] = dict(true=t_95, pred_local=pred_a, err_local=pred_a / t_95 - 1, one_over_p_local=e_loc,
                           pred_pair_TS=pred_b, err_pair_TS=(pred_b / t_95 - 1) if pred_b else None, one_over_p_TS=e_ts,
                           pred_wide=pred_c, err_wide=pred_c / t_95 - 1, one_over_p_wide=e_wide)
        direct[f"{group}|{short}"] = row

# ----------------------------------------------------------------------------- отношение кластер / одноярусная, «было → стало»
def ratio_old(crit):
    return {lab: RPT["ratio_cluster_to_single_power_SMF28"][lab] if crit == "power" else
            RPT[f"cluster|p95|SMF-28"][lab]["median"] / RPT[f"single|p95|SMF-28"][lab]["median"] for lab, _ in REG}
ratio_new = {}
for crit in ("power", "p95"):
    ratio_new[crit] = {lab: new[f"cluster|{crit}"]["cell"][lab]["median"] / new[f"single|{crit}"]["cell"][lab]["median"] for lab, _ in REG}
ratio_old_all = {c: ratio_old(c) for c in ("power", "p95")}

# ETSI
etsi = dict(
    old=dict(cluster_power=RPT["cluster|power|SMF-28"]["ETSI_s"], cluster_p95=RPT["cluster|p95|SMF-28"]["ETSI_s"],
             single_power=RPT["single|power|SMF-28"]["ETSI_s"], single_p95=RPT["single|p95|SMF-28"]["ETSI_s"]),
    new_delta0=dict(cluster_power=s_new[("cluster", "power")] / MK_PER_S, cluster_p95=s_new[("cluster", "p95")] / MK_PER_S,
                    single_power=s_new[("single", "power")] / MK_PER_S, single_p95=s_new[("single", "p95")] / MK_PER_S),
    new_L0_5km_delta1p5=dict(cluster_power=s_new_delta[("cluster", "power")] / MK_PER_S,
                             cluster_p95=s_new_delta[("cluster", "p95")] / MK_PER_S),
    old_L0_5km_delta1p5_point_power=S4["Б1 L0=5|δ=1,5 %|точечная|веса"]["tau_power_s"],
)
# термостаб.: коэффициент
ts_coef = {}
for grp in ("single", "cluster"):
    for crit in ("power", "p95"):
        ts_coef[f"old {grp}|{crit} ETSI"] = RPT[f"{grp}|{crit}|термостаб."]["ETSI_s"] / RPT[f"{grp}|{crit}|SMF-28"]["ETSI_s"]
        for lab, short in REG:
            if short.startswith("und"):
                ts_coef[f"old {grp}|{crit}|{short} median"] = (RPT[f"{grp}|{crit}|термостаб."][lab]["median"] /
                                                              RPT[f"{grp}|{crit}|SMF-28"][lab]["median"])
ts_coef["new (линейные режимы и ETSI) = alpha_SMF/alpha_TS"] = ALPHA_RATIO
ts_new_und = {}
for crit in ("power", "p95"):
    for lab in ("Подземный, консервативный грунт", "Подземный, базовый грунт"):
        sg = new[f"cluster|{crit}"]["sigma_mK"]
        ts_new_und[f"cluster|{crit}|{lab}"] = und_stats(lab, sg, ts=True)["median"] / und_stats(lab, sg)["median"]

res = dict(
    meta=dict(note="Приближённый пересчёт табл. 4 масштабированием по sigma*; ряды температуры не использовались",
              v_K_per_min=0.5, MK_per_s=MK_PER_S, alpha_ratio=ALPHA_RATIO),
    sigma_star_old_mK={f"{a}|{b}": v for (a, b), v in s_old.items()},
    sigma_star_new_mK_integralB={f"{a}|{b}": v for (a, b), v in s_new.items()},
    sigma_star_new_mK_point_cluster={f"{a}|{b}": v for (a, b), v in s_new_point.items()},
    sigma_star_new_mK_L0_5km_delta1p5={f"{a}|{b}": v for (a, b), v in s_new_delta.items()},
    sigma_ratio_new_old={f"{a}|{b}": s_new[(a, b)] / s_old[(a, b)] for (a, b) in s_old},
    new_table=new, new_table_L0_5km_delta1p5=new_delta,
    etsi=etsi, ratio_old=ratio_old_all, ratio_new=ratio_new,
    check_underground_reproduces_R10_max_rel_err=check_und,
    check_loo=dict(n_inside=len(loo_in), max_inside=max(loo_in), median_inside=float(np.median(loo_in)),
                   n_outside=len(loo_out), max_outside=max(loo_out) if loo_out else None, rows=loo),
    check_direct_p95_from_power=direct,
    thermostab_coef=ts_coef, thermostab_coef_new_underground=ts_new_und,
)
json.dump(res, open(OUT / "table4_scaling.json", "w", encoding="utf-8"), indent=1, ensure_ascii=False)


und_margin = {}
for crit in ("power", "p95"):
    sg = new[f"cluster|{crit}"]["sigma_mK"]
    ts_ = sorted(c * sg for c in und_units["Подземный, базовый грунт"].values())
    und_margin[crit] = dict(units_below_86400=[t for t in ts_ if t <= TAU_UND_MAX], n_extrap=sum(t > TAU_UND_MAX for t in ts_),
                            nearest_to_86400=min(ts_, key=lambda t: abs(t - TAU_UND_MAX)))
res["underground_base_extrapolation"] = und_margin
json.dump(res, open(OUT / "table4_scaling.json", "w", encoding="utf-8"), indent=1, ensure_ascii=False)
# ----------------------------------------------------------------------------- печать
def fmt(t):
    return f"{t:.2f} с" if t < 60 else (f"{t/60:.1f} мин" if t < 7200 else f"{t/3600:.1f} ч")

print("sigma* старые, мК:", {k: round(v, 3) for k, v in res["sigma_star_old_mK"].items()})
print("sigma* новые, мК :", {k: round(v, 3) for k, v in res["sigma_star_new_mK_integralB"].items()})
print("отношение нов/стар:", {k: round(v, 4) for k, v in res["sigma_ratio_new_old"].items()})
print("ETSI:", json.dumps(etsi, ensure_ascii=False))
print("подземный: воспроизведение regimes_point, макс. отн. ошибка:", max(check_und.values()))
for crit in ("power", "p95"):
    for lab, short in REG:
        og = "cluster|%s|SMF-28" % crit
        o = RPT[og][lab]; n = new[f"cluster|{crit}"]["cell"][lab]
        os_ = RPT["single|%s|SMF-28" % crit][lab]; ns = new[f"single|{crit}"]["cell"][lab]
        print(f"{crit:5s} {short:9s} КЛАСТЕР было {fmt(o['median'])} ({fmt(o['p05'])}-{fmt(o['p95'])}) ext {o['frac_extrapolated']:.3f} -> "
              f"стало {fmt(n['median'])} ({fmt(n['p05'])}-{fmt(n['p95'])}) ext {n['frac_extrapolated']} err {n['err_rel']:.3f}")
        print(f"{'':15s} ОДНОЯРУС. было {fmt(os_['median'])} ({fmt(os_['p05'])}-{fmt(os_['p95'])}) -> стало {fmt(ns['median'])} "
              f"({fmt(ns['p05'])}-{fmt(ns['p95'])}) err {ns['err_rel']:.3f}")
print("отношение было:", {c: {l[-12:]: round(v, 1) for l, v in d.items()} for c, d in ratio_old_all.items()})
print("отношение стало:", {c: {l[-12:]: round(v, 1) for l, v in d.items()} for c, d in ratio_new.items()})
print("LOO внутри: n=%d max=%.4f med=%.4f; снаружи: n=%d max=%s" % (len(loo_in), max(loo_in), np.median(loo_in), len(loo_out),
                                                                   max(loo_out) if loo_out else None))
for k, row in direct.items():
    print("direct", k, {s: (round(v.get('err_local', v.get('err')), 4), None if v.get('err_pair_TS') is None else round(v['err_pair_TS'], 4)) for s, v in row.items()})
print("und_base margin:", und_margin)
print("direct wide:", {k: {s_: round(v['err_wide'], 3) for s_, v in row.items() if 'err_wide' in v} for k, row in direct.items()})
print("TS coef:", {k: round(v, 3) for k, v in ts_coef.items()}, ts_new_und)
print("delta-вариант:", {k: {l[-12:]: fmt(c['median']) for l, c in v['cell'].items()} for k, v in new_delta.items()})
