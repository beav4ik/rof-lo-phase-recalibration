# -*- coding: utf-8 -*-
"""Прямой расчет интервалов по рядам температуры без экстраполяции (п. 4.4, табл. 4 статьи, подземный кабель).
Критические отклонения – из табл. 2. Нужны сырые ряды: python fetch_data.py --sets meteostat surfrad
Для каждой единицы (станция-месяц или сезон) sigma_T(tau) вычислено на сплошной сетке лагов, интервал – первое достижение
порога накопленным максимумом (интерполяция в лог-лог). Запуск: python scripts/regimes_direct.py
Выход: regimes_direct.json в ZHRE_OUT."""
import _bootstrap  # noqa: F401
import json, math
import numpy as np, pandas as pd
from scipy.interpolate import CubicSpline
from paths import OUT as OUT_DIR
import temperature_stats as ts
S = {"кластер95": .3351503, "кластер_ср": .4297764, "одноярусная95": .00748852, "одноярусная_ср": .00841883}
COAT = 39 / 3.7
SIG = {**S, **{k + "_покр": v * COAT for k, v in S.items()}, "кластер95_шум": S["кластер95"] * .9843,
       # крайние радиусы корреляции при ell >= 500 м (additional_checks.py: limit, large_ell)
       "кластер95_среднее_макс": S["кластер95"] * 1.035, "одноярусная95_среднее_макс": S["одноярусная95"] * 1.047,
       "кластер95_ell_беск": S["кластер95"] * 90.3405 / 80.4361, "одноярусная95_ell_3км": S["одноярусная95"] * 1.23714 / 1.79708,
       "одноярусная95_ell_беск": S["одноярусная95"] * 1.82356 / 1.79724}


def cross(tau, sig, s):
    m = np.maximum.accumulate(sig)
    if s <= m[0]: return tau[0] * s / m[0], True
    if s > m[-1]: return np.nan, False
    k = int(np.searchsorted(m, s)); a, b = k - 1, k
    if m[b] == m[a]: return tau[b], True
    return math.exp(math.log(tau[a]) + math.log(s / m[a]) / math.log(m[b] / m[a]) * math.log(tau[b] / tau[a])), True


def stat(v):
    v = np.array(v, float); ok = np.isfinite(v)
    w = np.where(ok, v, np.inf)   # недостигнутые – больше наибольшего лага
    q = [float(np.percentile(w, p, method="linear")) if np.isfinite(np.percentile(w, p, method="higher")) else None for p in (50, 5, 95)]
    return dict(медиана=q[0], p5=q[1], p95=q[2], n=len(v), не_достигнуто=int((~ok).sum()))


res = {}
# ---------- воздушный кабель
sites = {"Бондвилл": ("Bondville_IL", "bon"), "Пенн-Стейт": ("Penn_State_PA", "psu")}
LM = np.array([1, 2, 3, 4, 5, 6, 8, 10, 12, 15, 20, 25, 30, 40, 50, 60, 75, 90, 120, 150, 180, 240, 300, 360, 480, 600, 720, 960, 1200, 1440])
SUB = np.array([1., 2., 5., 10., 20., 30., 45.])
series = [ts.load_surfrad_month(d, p, y, m) for d, p in sites.values() for y in (2021, 2022) for m in (1, 4, 7, 10)]
for tc in (120., 730.):
    units, mean_ratio, lin = {k: [] for k in SIG}, [], []
    for s in series:
        x = ts.clean_segment(s).values.astype(float); bad = ~np.isfinite(x)
        f = pd.Series(x).interpolate(limit_direction="both").values
        y = ts.first_order_filter(f, 60., tc); y[:120] = np.nan
        for i in np.flatnonzero(bad): y[i:i + 120] = np.nan
        sg = [math.sqrt(np.nanmean(ts.inc(y, L) ** 2)) for L in LM]
        mn = [np.nanmean(ts.inc(y, L)) for L in LM]
        ok = np.isfinite(y); seg = np.flatnonzero(np.diff(np.r_[0, ok.astype(int), 0]))
        acc = np.zeros(len(SUB)); n = 0; t = np.arange(len(y)) * 60.
        for a, b in zip(seg[::2], seg[1::2]):
            if b - a < 30: continue
            cs = CubicSpline(t[a:b], y[a:b])
            acc += [np.sum((cs(t[a:b - 1] + u) - y[a:b - 1]) ** 2) for u in SUB]; n += b - a - 1
        tau, sig = np.r_[SUB, LM * 60.], np.r_[np.sqrt(acc / n), sg]
        for k, v in SIG.items(): units[k].append(cross(tau, sig, v)[0])
        lin.append(60 * S["одноярусная95"] / sg[0])          # линейная интерполяция внутри минуты
        mean_ratio.append(max(abs(a / b) for a, b in zip(mn[:14], sg[:14])))
    res[f"воздух_{tc:.0f}с"] = {**{k: stat(v) for k, v in units.items()}, "одноярусная95_линейно": stat(lin),
                                "наиб_|среднее|/СКО_до_40мин": max(mean_ratio)}
# ---------- подземный кабель
s = ts.load_meteostat(); grid = pd.date_range(s.index[0], s.index[-1], freq="1h")
xf = s.reindex(grid).interpolate(limit_direction="both").values.astype(float)
cut = 90 * 24; sl = slice(cut, len(grid) - cut)
sea, yr = ts.season_idx(grid.month.values)[sl], grid.year.values[sl]
LH = np.unique(np.round(np.geomspace(1, 24 * 60, 90)).astype(int)); LH = np.unique(np.r_[LH, 3, 24, 36, 48, 72, 336])
for name in ("грунт_консервативный", "грунт_базовый"):
    p = ts.SOILS[name]; y = ts.soil_filter(xf, 3600., p["kappa"], p["z"])[sl]; N = len(y)
    cs = CubicSpline(np.arange(N) * 3600., y); U = np.array([60., 300., 600., 1800.])
    ds = [np.r_[cs(np.arange(N - 1) * 3600. + u) - y[:-1], np.nan] for u in U] + [np.r_[ts.inc(y, L), np.full(L, np.nan)] for L in LH]
    tau = np.r_[U, LH * 3600.]
    units, linq, mr, ratio24, names = {k: [] for k in SIG}, {k: [] for k in SIG}, [], [], []
    for a in np.unique(yr):
        for q in range(4):
            m = (yr == a) & (sea == q)
            if m.sum() < 300: continue
            cnt = np.array([np.isfinite(d[m]).sum() for d in ds]); keep = cnt >= 300
            sg = np.array([math.sqrt(np.nanmean(d[m] ** 2)) if k else np.nan for d, k in zip(ds, keep)])[keep]
            mn = np.array([np.nanmean(d[m]) if k else np.nan for d, k in zip(ds, keep)])[keep]; t = tau[keep]
            slope = math.exp(np.mean([math.log(sg[t == u][0] / u) for u in (60., 600., 3600., 10800.)]))
            for k, v in SIG.items(): units[k].append(cross(t, sg, v)[0]); linq[k].append(v / slope)
            names.append(f"{a}-{ts.SEASONS[q]}")
            mr.append([float(abs(mn[t == u][0]) / sg[t == u][0]) for u in (3600., 86400.)])
            ratio24.append(float(sg[t == 86400.][0] / 86400. / slope))
    d14 = np.abs(ts.inc(y, 336)); w = pd.Series(y).rolling(337); rng = (w.max() - w.min()).dropna().values
    res[name] = {**{k: dict(прямо=stat(units[k]), линейно=stat(linq[k])) for k in SIG},
                 "отношение_к_линейному_24ч": stat(ratio24), "|среднее|/СКО_1ч": stat([a[0] for a in mr]), "|среднее|/СКО_24ч": stat([a[1] for a in mr]),
                 "|dT|14сут_пс/км_5_50_95": [float(39 * np.percentile(d14, z)) for z in (5, 50, 95)],
                 "доля_|dT|14сут>=47пс/км": float(np.mean(39 * d14 >= 47)), "размах14сут_пс/км_50": float(39 * np.median(rng)), "единиц": len(names)}
json.dump(res, open(OUT_DIR / "regimes_direct.json", "w", encoding="utf8"), ensure_ascii=False, indent=1)
f = lambda d, u: " / ".join("–" if d[k] is None else f"{d[k]/u:.4g}" for k in ("медиана", "p5", "p95")) + f" (н/д {d['не_достигнуто']})"
for r, d in res.items():
    print("==", r)
    for k, v in d.items():
        if isinstance(v, dict) and "прямо" in v: print(f"  {k:24s} ч  прямо {f(v['прямо'],3600)} | линейно {f(v['линейно'],3600)}")
        elif isinstance(v, dict): print(f"  {k:28s} {f(v, 1 if 'ноше' in k or '|' in k else 60)}")
        else: print("  ", k, v)
