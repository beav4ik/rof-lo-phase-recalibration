# -*- coding: utf-8 -*-
"""
sigma_units.py – sigma_dT(tau) по «единицам разброса». Только чтение сырых данных из
data/raw/ (их загружает fetch_data.py), ничего не скачивает; случайных величин нет. Использует функции temperature_stats.py.

Единицы разброса (по ним берутся медиана и 5/95 %-ные процентили интервала):
  воздух, воздушный кабель: станция-месяц SURFRAD (Бондвилл IL, Пенн-Стейт PA; январь/апрель/июль/октябрь 2021 и 2022) – 16 единиц;
  подземный кабель: сезон-год ряда Москва-ВДНХ (Meteostat, 2018–2026) – календарный год начала приращения × сезон
                    (зима = дек, янв, фев; ...); берутся единицы с достаточным числом пар.
Запуск:  python src/sigma_units.py   ->  sigma_units.csv и sigma_units_120.csv в каталоге результатов (ZHRE_OUT, по умолчанию results_check/).
"""
from __future__ import annotations

import math
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.interpolate import CubicSpline

import temperature_stats as ts

from paths import OUT as OUT_DIR
OUT = OUT_DIR / "sigma_units.csv"
OUT120 = OUT_DIR / "sigma_units_120.csv"

LAGS_MIN = [1, 2, 5, 10, 20, 30, 60]            # мин, SURFRAD (шаг 1 мин)
SUBMIN_S = [1.0, 2.0, 5.0, 10.0, 20.0, 30.0]    # с, сплайн по сглаженному ряду (только для кабеля с tau_c >= 100 с)
TAU_CABLE = {"кабель_366с": ts.TAU_C_BASE, "кабель_732с": ts.TAU_C_SLOW}
LAGS_H = [1, 3, 6, 12, 24]                      # ч, Москва
UG_SPLINE_S = [1.0, 10.0, 60.0, 600.0]          # с
N_MIN_PAIRS = 300


def _acc(store, key, d):
    d = d[np.isfinite(d)]
    if len(d):
        s2, n = store.get(key, (0.0, 0))
        store[key] = (s2 + float(np.sum(d.astype(np.float64) ** 2)), n + len(d))


def surfrad_units():
    """Возвращает список строк: режим, единица, tau_s, D, n, sigma."""
    rows = []
    sites = {"Бондвилл": ("Bondville_IL", "bon"), "Пенн-Стейт": ("Penn_State_PA", "psu")}
    for site, (dirn, pref) in sites.items():
        for year in (2021, 2022):
            for month in (1, 4, 7, 10):
                s = ts.load_surfrad_month(dirn, pref, year, month)
                if s is None:
                    continue
                x = ts.clean_segment(s).values.astype(float)
                unit = f"{site} {year}-{month:02d}"
                se = ts.SEASONS[int(ts.season_idx(np.array([month]))[0])]
                acc = {}
                for L in LAGS_MIN:
                    _acc(acc, ("воздух", L * 60.0), ts.inc(x, L))
                bad = ~np.isfinite(x)
                for name, tau_c in TAU_CABLE.items():
                    filled = pd.Series(np.where(bad, np.nan, x)).interpolate(limit_direction="both").values
                    y = ts.first_order_filter(filled, 60.0, tau_c)
                    mask = np.zeros(len(y), bool)
                    mask[:120] = True
                    for i in np.flatnonzero(bad):
                        mask[i:i + 120] = True
                    y[mask] = np.nan
                    y[bad] = np.nan
                    for L in LAGS_MIN:
                        _acc(acc, (name, L * 60.0), ts.inc(y, L))
                    ok = np.isfinite(y)
                    tt = np.arange(len(y)) * 60.0
                    segs = np.flatnonzero(np.diff(np.concatenate([[0], ok.astype(int), [0]])))
                    for a, b in zip(segs[::2], segs[1::2]):
                        if b - a < 30:
                            continue
                        cs = CubicSpline(tt[a:b], y[a:b])
                        for tau in SUBMIN_S:
                            _acc(acc, (name, tau), cs(tt[a:b - 1] + tau) - y[a:b - 1])
                for (regime, tau), (s2, n) in acc.items():
                    D = s2 / n
                    if regime == "воздух":
                        D = max(D - ts.SURFRAD_QUANT_VAR, 0.0)       # шум квантования 0,1 К 
                    rows.append(dict(regime=regime, unit=unit, site=site, year=year, season=se, tau_s=tau,
                                     n=n, sigma_K=math.sqrt(D)))
    return rows


def moscow_underground_units():
    s = ts.load_meteostat()
    grid = pd.date_range(s.index[0], s.index[-1], freq="1h")
    obs = s.reindex(grid)
    x_fill = obs.interpolate(limit_direction="both").values.astype(float)
    sea = ts.season_idx(grid.month.values)
    yr = grid.year.values
    cut = 90 * 24
    sl = slice(cut, len(grid) - cut)
    t_s = np.arange(len(grid)) * 3600.0
    ug = {n: ts.soil_filter(x_fill, 3600.0, p["kappa"], p["z"]) for n, p in ts.SOILS.items()}
    ug["грунт_эмпирический"] = ts.first_order_filter(x_fill, 3600.0, ts.TAU_UG_EMP)
    rows = []
    for name, y in ug.items():
        ysl, msl, ysl_y = y[sl], sea[sl], yr[sl]
        acc = {}
        def put(tau, d, idx0):
            for se in range(4):
                for yy in np.unique(ysl_y):
                    m = (msl[idx0] == se) & (ysl_y[idx0] == yy)
                    _acc(acc, (tau, se, int(yy)), d[m])
        for L in LAGS_H:
            d = ts.inc(ysl, L)
            put(L * 3600.0, d, np.arange(len(ysl) - L))
        cs = CubicSpline(t_s[sl], ysl)
        for tau in UG_SPLINE_S:
            d = cs(t_s[sl][:-1] + tau) - ysl[:-1]
            put(tau, d, np.arange(len(ysl) - 1))
        for (tau, se, yy), (s2, n) in acc.items():
            if n < N_MIN_PAIRS * (1 if tau >= 3600 else 1):
                continue
            rows.append(dict(regime="подземный_" + name, unit=f"Москва {yy} {ts.SEASONS[se]}", site="Москва-ВДНХ",
                             year=yy, season=ts.SEASONS[se], tau_s=tau, n=n, sigma_K=math.sqrt(s2 / n)))
    return rows


def main():
    global TAU_CABLE
    rows = surfrad_units() + moscow_underground_units()
    df = pd.DataFrame(rows)
    df.to_csv(OUT, index=False, encoding="utf-8-sig", float_format="%.6g")
    print(OUT, len(df), "строк;", df.groupby("regime")["unit"].nunique().to_dict())
    # воздушный кабель с постоянной времени 120 с (консервативная граница, табл. 4 статьи)
    TAU_CABLE = {"кабель_120с": 120.0}
    d = pd.DataFrame(surfrad_units())
    d = d[d.regime == "кабель_120с"]
    d.to_csv(OUT120, index=False, encoding="utf-8-sig")
    print(OUT120, len(d), "строк")


if __name__ == "__main__":
    main()
