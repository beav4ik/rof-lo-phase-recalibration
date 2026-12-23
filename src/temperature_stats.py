#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
temperature_stats.py – статистика приращений температуры для модели статьи ЖРЭ
Только чтение сырых данных из data/raw/ (их загружает fetch_data.py), ничего не скачивает.

Что считается
-------------
1. Структурная функция D_T(tau) = E[(T(t+tau) - T(t))^2] и квантили |dT|, |dT|/tau
   (медиана, 90 %, 99 %), по сезонам, для трёх режимов:
     - "воздух"            – ряд температуры воздуха без фильтра;
     - "воздушный кабель"  – воздух через фильтр 1-го порядка с постоянной tau_c;
     - "подземный кабель"  – воздух через частотную характеристику грунта
                              H(w) = exp(-(1+i) z sqrt(w / 2 kappa)) (решение уравнения
                              теплопроводности для гармонической температуры поверхности),
                              плюс эмпирический вариант: фильтр 1-го порядка с tau = 12,7 сут.
2. Источники рядов (все открытые, лежат в данные_температуры/):
     - Meteostat bulk, Москва-ВДНХ 27612, ~8 лет, шаг 1 ч (с 2020 г.), 3 ч в 2018 г.;
     - NOAA SURFRAD, Бондвилл (IL) и Пенн-Стейт (PA), шаг 1 мин, январь/апрель/июль/октябрь 2021 и 2022;
     - NOAA ASOS 1-min, KCMI (Шампейн, IL) – для контроля и для пары станций;
3. Разностная изменчивость между станциями: Хельсинки (FMI, 8 станций, 10 мин),
   Москва (ISD: ВДНХ, Шереметьево, Внуково, Домодедово), пара SURFRAD Бондвилл – ASOS KCMI.

Запуск (из любого каталога):
    python src/temperature_stats.py --only moscow|surfrad|spatial|all   # результаты в ZHRE_OUT (по умолчанию results_check/)
    python temperature_stats.py --only moscow|surfrad|spatial
Все числа получены в работе; выходные файлы перечислены в конце вывода.
Случайных величин нет, зёрна не нужны.
"""
from __future__ import annotations

import argparse
import glob
import gzip
import io
import json
import math
import os
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.interpolate import CubicSpline
from scipy.signal import lfilter

from paths import RAW as DATA, OUT as OUT_DIR
OUT_CSV = OUT_DIR / "D_T_tau.csv"
OUT_SPATIAL = OUT_DIR / "spatial_difference.csv"
OUT_JSON = OUT_DIR / "results_temperature_stats.json"

# ---------------------------------------------------------------- параметры из источников
# GSI/TU Darmstadt (Bousonville, Rausch, DIPAC09, TUPB35), с. 2-3: R_{a->c} C_c >= r_c * (c rho)_SiO2 / (2 alpha),
# r_c = 6 мм, alpha = 13,6 Вт/(м2 К) (воздух 2 м/с), (c rho)_SiO2 = 1,66e6 Дж/(м3 К).
R_C, ALPHA, C_RHO = 6e-3, 13.6, 1.66e6
TAU_C_BASE = R_C * C_RHO / (2.0 * ALPHA)  # ~366 с; нижняя оценка по источнику
TAU_C_FAST = TAU_C_BASE / 49.0            # волокно с одной акрилатной оболочкой: "в 49 раз быстрее" (там же, с. 3)
TAU_C_SLOW = 2.0 * TAU_C_BASE             # получено в работе: кабель вдвое толще (tau ~ r_c), ориентир чувствительности
# Azendorf et al. (OFC/JLT): подземный кабель на глубине ~1 м, фильтр 1-го порядка, 12,7 сут.
TAU_UG_EMP = 12.7 * 86400.0
# SURFRAD: температура воздуха в файлах с разрешением 0,1 К (README_SURFRAD); дисперсия шума квантования приращения
SURFRAD_QUANT_VAR = 2.0 * (0.1 ** 2) / 12.0
# Busby 2016 (QJEGH 49, 138-146), 56 станций Met Office, слой 50-100 см: диапазон 0,3517...2,4691e-6 м2/с;
# медианы: песок 0,9961, суглинок 0,7173, глина 1,0295 (e-6 м2/с).
SOILS = {
    "грунт_консервативный": dict(kappa=2.4691e-6, z=0.7),  # max диффузии, мин глубина -> наименьшее затухание
    "грунт_базовый": dict(kappa=0.7173e-6, z=1.0),         # медиана суглинка, середина глубин 0,7-1,2 м
    "грунт_медленный": dict(kappa=0.3517e-6, z=1.2),       # min диффузии, max глубина
}
SEASONS = ["зима", "весна", "лето", "осень"]  # ДЯФ, МАМ, ИИА, СОН
ETSI_RATE = 0.5  # К/мин, испытание Nb ETSI EN 300 019-2-1 (как в статье)


def season_idx(month: np.ndarray) -> np.ndarray:
    m = np.asarray(month)
    return np.where((m == 12) | (m <= 2), 0, np.where(m <= 5, 1, np.where(m <= 8, 2, 3)))


# ---------------------------------------------------------------- фильтры
def first_order_filter(x: np.ndarray, dt: float, tau: float) -> np.ndarray:
    """Фильтр 1-го порядка dy/dt = (x - y)/tau, точная дискретизация для кусочно-постоянного входа."""
    a = math.exp(-dt / tau)
    x0 = x[0]
    y, _ = lfilter([1.0 - a], [1.0, -a], x, zi=[a * x0])
    return y


def soil_filter(x: np.ndarray, dt: float, kappa: float, z: float) -> np.ndarray:
    """Решение уравнения теплопроводности для полупространства: T(z,t) при T(0,t)=x(t).
    Гармоника e^{i w t} умножается на exp(-(1+i) z sqrt(w/(2 kappa))): амплитуда exp(-z/d), запаздывание z/d рад,
    d = sqrt(2 kappa / w). Ряд зеркально достраивается с обеих сторон, чтобы убрать скачок на краях."""
    n = len(x)
    xp = np.concatenate([x[::-1], x, x[::-1]])
    X = np.fft.rfft(xp)
    w = 2.0 * np.pi * np.fft.rfftfreq(len(xp), d=dt)
    H = np.exp(-(1.0 + 1.0j) * z * np.sqrt(w / (2.0 * kappa)))
    y = np.fft.irfft(X * H, n=len(xp))
    return y[n:2 * n]


def soil_gain_phase(period_s: float, kappa: float, z: float):
    w = 2 * np.pi / period_s
    d = math.sqrt(2 * kappa / w)
    return math.exp(-z / d), z / d / w  # амплитудный коэффициент, запаздывание в с


# ---------------------------------------------------------------- статистика приращений
def inc(x: np.ndarray, lag: int) -> np.ndarray:
    return x[lag:] - x[:-lag]


def summarize(d: np.ndarray, tau_s: float):
    d = d[np.isfinite(d)]
    n = len(d)
    if n < 30:
        return None
    a = np.abs(d).astype(np.float64)
    q = np.quantile(a, [0.5, 0.9, 0.99])
    tmin = tau_s / 60.0
    rms = float(np.sqrt(np.mean(a ** 2)))
    return dict(
        n=int(n), D_K2=float(np.mean(a ** 2)), sigma_K=rms,
        q50_K=float(q[0]), q90_K=float(q[1]), q99_K=float(q[2]),
        r50_Kmin=float(q[0] / tmin), r90_Kmin=float(q[1] / tmin), r99_Kmin=float(q[2] / tmin),
        q999_K=float(np.quantile(a, 0.999)), max_K=float(a.max()),
        frac_rate_gt_ETSI=float(np.mean(a / tmin > ETSI_RATE)),  # доля приращений темпа выше 0,5 К/мин
        v_eff_Kmin=float(2.0 * rms / tmin),            # v в модели sigma_T = v t / 2
        etsi_sigma_ratio=float(0.25 * tmin / rms),     # sigma_ETSI = 0.5*t/2 по сравнению с реальным
        etsi_rate_ratio_q99=float(ETSI_RATE / (q[2] / tmin)) if q[2] > 0 else float("nan"),
    )


class Collector:
    """Копит приращения по (режим, источник, сезон, tau) и потом сворачивает в строки CSV."""

    def __init__(self):
        self.store: dict[tuple, list[np.ndarray]] = {}

    def add(self, regime, source, season, tau_s, d):
        self.store.setdefault((regime, source, int(season), float(tau_s)), []).append(d.astype(np.float32))

    def rows(self):
        out = []
        keys = sorted({(r, s, t) for (r, s, _, t) in self.store})
        for regime, source, tau in keys:
            allp = []
            for se in range(4):
                lst = self.store.get((regime, source, se, tau))
                if not lst:
                    continue
                dd = np.concatenate(lst)
                allp.append(dd)
                st = summarize(dd, tau)
                if st:
                    out.append(dict(regime=regime, source=source, season=SEASONS[se], tau_s=tau, **st))
            if allp:
                st = summarize(np.concatenate(allp), tau)
                if st:
                    out.append(dict(regime=regime, source=source, season="год", tau_s=tau, **st))
        return out


# ---------------------------------------------------------------- загрузка: Meteostat
def load_meteostat():
    p = DATA / "raw_meteostat" / "27612_hourly.csv.gz"
    df = pd.read_csv(p, header=None,
                     names="date hour temp dwpt rhum prcp snow wdir wspd wpgt pres tsun coco".split())
    t = pd.to_datetime(df["date"]) + pd.to_timedelta(df["hour"], unit="h")  # UTC
    s = pd.Series(df["temp"].values, index=t).dropna()
    s = s[~s.index.duplicated()]
    return s


def moscow_stats(col: Collector, info: dict):
    s = load_meteostat()
    grid = pd.date_range(s.index[0], s.index[-1], freq="1h")
    obs = s.reindex(grid)                      # NaN там, где наблюдений нет (3-часовой период)
    filled = obs.interpolate(limit_direction="both")
    x_obs = obs.values.astype(float)
    x_fill = filled.values.astype(float)
    month = grid.month.values
    sea = season_idx(month)
    info["moscow"] = dict(n_obs=int(obs.notna().sum()), t_start=str(grid[0]), t_end=str(grid[-1]),
                          hourly_since="2020-01-01 (2018 – 3 ч, 2019 – смешанный)")
    src = "Москва-ВДНХ Meteostat 27612 2018-2026"
    lags_h = [1, 2, 3, 4, 6, 12, 24]

    # воздух: только реальные пары наблюдений
    for L in lags_h:
        d = inc(x_obs, L)
        for se in range(4):
            col.add("воздух", src, se, L * 3600.0, d[sea[:-L] == se])

    # воздушный кабель: апсэмплинг до 1 мин (кусочно-линейно), фильтр 1-го порядка, выборка в узлах сетки
    for name, tau_c in (("воздушный кабель tau_c=%.0f с" % TAU_C_BASE, TAU_C_BASE),
                        ("воздушный кабель tau_c=%.1f с" % TAU_C_FAST, TAU_C_FAST),
                        ("воздушный кабель tau_c=%.0f с" % TAU_C_SLOW, TAU_C_SLOW)):
        t_min = np.arange(0, (len(grid) - 1) * 60 + 1)
        xm = np.interp(t_min, np.arange(len(grid)) * 60.0, x_fill)
        ym = first_order_filter(xm, 60.0, tau_c)
        y_h = ym[::60]
        y_h = np.where(np.isfinite(x_obs), y_h, np.nan)
        for L in lags_h:
            d = inc(y_h, L)
            for se in range(4):
                col.add(name, src, se, L * 3600.0, d[sea[:-L] == se])

    # подземный кабель: грунт и эмпирический фильтр; края (90 сут.) отбрасываются
    cut = 90 * 24
    sl = slice(cut, len(grid) - cut)
    ug = {}
    for name, p in SOILS.items():
        ug[f"подземный кабель {name} (kappa={p['kappa']*1e6:.2f}e-6, z={p['z']} м)"] = \
            soil_filter(x_fill, 3600.0, p["kappa"], p["z"])
    ug["подземный кабель эмпирический (фильтр 1-го пор., 12,7 сут.)"] = first_order_filter(x_fill, 3600.0, TAU_UG_EMP)
    # для эмпирического фильтра нужен прогрев: начальное состояние = первое значение; 90 сут. > 7 tau? нет, 12,7 сут. – достаточно
    t_s = np.arange(len(grid)) * 3600.0
    for name, y in ug.items():
        ysl = y[sl]
        msl = sea[sl]
        for L in lags_h:
            d = inc(ysl, L)
            for se in range(4):
                col.add(name, src + " (непрерывный ряд)", se, L * 3600.0, d[msl[:-L] == se])
        # tau < 1 ч: кубический сплайн по гладкому (низкочастотному) отфильтрованному ряду
        cs = CubicSpline(t_s[sl], ysl)
        for tau in (1.0, 10.0, 60.0, 600.0):
            d = cs(t_s[sl][:-1] + tau) - ysl[:-1]
            for se in range(4):
                col.add(name, src + " (непрерывный ряд)", se, tau, d[msl[:-1] == se])

    # контроль: затухание и запаздывание по гармоникам
    ctl = {}
    for name, p in SOILS.items():
        for per_name, per in (("сутки", 86400.0), ("7 сут.", 7 * 86400.0), ("год", 365.25 * 86400.0)):
            a, lag = soil_gain_phase(per, p["kappa"], p["z"])
            ctl[f"{name}|{per_name}"] = dict(amplitude_ratio=a, delay_h=lag / 3600.0)
    for per_name, per in (("сутки", 86400.0), ("7 сут.", 7 * 86400.0), ("год", 365.25 * 86400.0)):
        w = 2 * np.pi / per
        ctl[f"эмпирический 12,7 сут.|{per_name}"] = dict(
            amplitude_ratio=1 / math.sqrt(1 + (w * TAU_UG_EMP) ** 2),
            delay_h=math.atan(w * TAU_UG_EMP) / w / 3600.0)
    info["soil_control"] = ctl
    # годовой размах: воздух и подземный (проверка по Azendorf: ~25-28 К на глубине ~1 м)
    pp = {}
    pp["воздух (по часовому ряду, 2020-2025)"] = float(np.nanpercentile(x_obs, 99.5) - np.nanpercentile(x_obs, 0.5))
    for name, y in ug.items():
        ys = y[sl]
        pp[name] = float(np.percentile(ys, 99.5) - np.percentile(ys, 0.5))
    info["peak_to_peak_995_K"] = pp
    # собственный спектр: доля дисперсии приращений 1 ч в суточной полосе для справки
    return x_obs, x_fill, grid


# ---------------------------------------------------------------- загрузка: SURFRAD
def load_surfrad_month(site: str, prefix: str, year: int, month: int):
    files = []
    d0 = pd.Timestamp(year, month, 1)
    ndays = (d0 + pd.offsets.MonthEnd(0)).day
    for d in range(ndays):
        doy = (d0 + pd.Timedelta(days=d)).day_of_year
        f = DATA / "raw_surfrad" / site / f"{prefix}{year % 100:02d}{doy:03d}.dat"
        if f.exists():
            files.append(f)
    frames = []
    for f in files:
        df = pd.read_csv(f, sep=r"\s+", skiprows=2, header=None, usecols=[0, 2, 3, 4, 5, 38, 39],
                         names=["y", "mo", "d", "h", "mi", "T", "q"])
        frames.append(df)
    if not frames:
        return None
    df = pd.concat(frames, ignore_index=True)
    t = pd.to_datetime(dict(year=df.y, month=df.mo, day=df.d, hour=df.h, minute=df.mi))
    T = df["T"].where((df["T"] > -900) & (df["q"] == 0))
    s = pd.Series(T.values, index=t)
    s = s[~s.index.duplicated()]
    full = pd.date_range(d0, d0 + pd.offsets.MonthEnd(0) + pd.Timedelta(hours=23, minutes=59), freq="1min")
    return s.reindex(full)


def clean_segment(s: pd.Series, max_gap=10):
    """Заполняет короткие пропуски (<= max_gap мин) линейно, длинные оставляет NaN."""
    return s.interpolate(limit=max_gap, limit_area="inside")


def surfrad_stats(col: Collector, info: dict):
    sites = {"Бондвилл IL": ("Bondville_IL", "bon"), "Пенн-Стейт PA": ("Penn_State_PA", "psu")}
    lags_min = [1, 2, 5, 10, 20, 30, 60, 120, 180, 360, 720, 1440]
    tau_cs = [("воздушный кабель tau_c=%.0f с" % TAU_C_BASE, TAU_C_BASE),
              ("воздушный кабель tau_c=%.1f с" % TAU_C_FAST, TAU_C_FAST),
              ("воздушный кабель tau_c=%.0f с" % TAU_C_SLOW, TAU_C_SLOW)]
    cover = {}
    series = {}
    for site, (dirn, pref) in sites.items():
        for year in (2021, 2022):
            for month in (1, 4, 7, 10):
                s = load_surfrad_month(dirn, pref, year, month)
                if s is None:
                    continue
                cover[f"{site} {year}-{month:02d}"] = float(s.notna().mean())
                sc = clean_segment(s)
                x = sc.values.astype(float)
                series[(site, year, month)] = x
                se = int(season_idx(np.array([month]))[0])
                src = f"SURFRAD {site}"
                # воздух
                POOL = "SURFRAD оба участка"
                for L in lags_min:
                    d_ = inc(x, L)
                    col.add("воздух", src, se, L * 60.0, d_)
                    col.add("воздух", POOL, se, L * 60.0, d_)
                # кабель: фильтрация по непрерывному куску; первые 1 ч и 1 ч после длинных пропусков -> NaN
                bad = ~np.isfinite(x)
                for name, tau_c in tau_cs:
                    xi = np.where(bad, np.nan, x)
                    filled = pd.Series(xi).interpolate(limit_direction="both").values
                    y = first_order_filter(filled, 60.0, tau_c)
                    mask = np.zeros(len(y), bool)
                    mask[:120] = True
                    idx = np.flatnonzero(bad)
                    for i in idx:
                        mask[i:i + 120] = True
                    y[mask] = np.nan
                    y[bad] = np.nan
                    for L in lags_min:
                        d_ = inc(y, L)
                        col.add(name, src, se, L * 60.0, d_)
                        col.add(name, POOL, se, L * 60.0, d_)
                    # tau < 1 мин: кубический сплайн по сглаженному ряду (фильтр срезает всё выше ~1/(2 pi tau_c))
                    if tau_c >= 100:
                        ok = np.isfinite(y)
                        tt = np.arange(len(y)) * 60.0
                        # сплайн по непрерывным кускам >= 10 точек
                        segs = np.flatnonzero(np.diff(np.concatenate([[0], ok.astype(int), [0]])))
                        for a, b in zip(segs[::2], segs[1::2]):
                            if b - a < 30:
                                continue
                            cs = CubicSpline(tt[a:b], y[a:b])
                            for tau in (1.0, 10.0):
                                d_ = cs(tt[a:b - 1] + tau) - y[a:b - 1]
                                col.add(name, src, se, tau, d_)
                                col.add(name, POOL, se, tau, d_)
    info["surfrad_coverage"] = cover
    return series


def air_extrapolation(rows):
    """Показатель степени D ~ tau^beta по воздуху на 1-10 мин (SURFRAD, год) и экстраполяция до 10 и 1 с."""
    res = {}
    for src in sorted({r["source"] for r in rows if r["source"].startswith("SURFRAD")}):
        sel = {r["tau_s"]: r for r in rows if r["regime"] == "воздух" and r["source"] == src and r["season"] == "год"}
        ts = [60.0, 120.0, 300.0, 600.0]
        if not all(t in sel for t in ts):
            continue
        lt = np.log(ts)
        Dc = [max(sel[t]["D_K2"] - SURFRAD_QUANT_VAR, 1e-9) for t in ts]  # без шума квантования 0,1 К
        ld = np.log(Dc)
        beta = float(np.polyfit(lt, ld, 1)[0])
        s60 = math.sqrt(Dc[0])
        res[src] = dict(beta=beta,
                        sigma_60s=s60,
                        sigma_10s_extrap=float(s60 * (10.0 / 60.0) ** (beta / 2)),
                        sigma_1s_extrap=float(s60 * (1.0 / 60.0) ** (beta / 2)),
                        sigma_1s_linear_bound=float(s60 / 60.0))
    return res


# ---------------------------------------------------------------- пространственная разность
def haversine_km(la1, lo1, la2, lo2):
    R = 6371.0
    p1, p2 = math.radians(la1), math.radians(la2)
    dphi = p2 - p1
    dl = math.radians(lo2 - lo1)
    a = math.sin(dphi / 2) ** 2 + math.cos(p1) * math.cos(p2) * math.sin(dl / 2) ** 2
    return 2 * R * math.asin(math.sqrt(a))


def load_helsinki():
    d = DATA / "raw_multistation" / "helsinki_fmi"
    names, pos_order = None, None
    frames = []
    for f in sorted(d.glob("fmi_helsinki_t2m_*.xml")):
        s = f.read_text(encoding="utf-8")
        nm = re.findall(r'locationcode/name">([^<]*)<', s)
        # имена идут парами (Location + feature); берём из блоков target:Location
        blocks = re.findall(r"<target:Location .*?</target:Location>", s, re.S)
        nm = [re.findall(r'locationcode/name">([^<]*)<', b)[0] for b in blocks]
        m = re.search(r"<gmlcov:positions>(.*?)</gmlcov:positions>", s, re.S)
        rows = [r.split() for r in m.group(1).strip().splitlines()]
        lat = np.array([float(r[0]) for r in rows])
        lon = np.array([float(r[1]) for r in rows])
        ts = np.array([int(r[2]) for r in rows])
        v = re.search(r"<gml:doubleOrNilReasonTupleList>(.*?)</gml:doubleOrNilReasonTupleList>", s, re.S)
        vals = np.array([float(x) for x in v.group(1).split()])
        assert len(vals) == len(rows), (f, len(vals), len(rows))
        # станции: уникальные (lat, lon) в порядке появления
        uniq = []
        for a, b in zip(lat, lon):
            if (a, b) not in uniq:
                uniq.append((a, b))
        assert len(uniq) == len(nm), (f, len(uniq), len(nm))
        sidx = {u: nm[i] for i, u in enumerate(uniq)}
        coord = {nm[i]: u for i, u in enumerate(uniq)}
        df = pd.DataFrame(dict(st=[sidx[(a, b)] for a, b in zip(lat, lon)], t=pd.to_datetime(ts, unit="s"), v=vals))
        frames.append(df)
        names = coord if names is None else names
    df = pd.concat(frames, ignore_index=True).drop_duplicates(["st", "t"])
    wide = df.pivot(index="t", columns="st", values="v").sort_index()
    wide = wide.reindex(pd.date_range(wide.index.min(), wide.index.max(), freq="10min"))  # разрывы между неделями/месяцами -> NaN
    return wide, names


def pair_stats(wide: pd.DataFrame, coords: dict, lags_steps: dict, dt_s: float, label: str):
    """Для всех пар станций: дисперсия разности приращений, коэффициент корреляции приращений.
    lags_steps: {имя tau: число шагов}."""
    rows = []
    cols = list(wide.columns)
    sea_all = season_idx(wide.index.month.values)
    for i in range(len(cols)):
        for j in range(i + 1, len(cols)):
            a, b = cols[i], cols[j]
            r = haversine_km(*coords[a], *coords[b])
            xa, xb = wide[a].values, wide[b].values
            for tname, L in lags_steps.items():
                da, db = inc(xa, L), inc(xb, L)
                ok = np.isfinite(da) & np.isfinite(db)
                for se in list(range(4)) + [-1]:
                    m = ok if se < 0 else ok & (sea_all[:-L] == se)
                    if m.sum() < 200:
                        continue
                    A, B = da[m], db[m]
                    Da, Db = np.mean(A ** 2), np.mean(B ** 2)
                    Dd = np.mean((A - B) ** 2)
                    rho = float(np.mean(A * B) / math.sqrt(Da * Db))
                    rows.append(dict(set=label, st_a=a, st_b=b, r_km=r, tau=tname, tau_s=L * dt_s,
                                     season=("год" if se < 0 else SEASONS[se]), n=int(m.sum()),
                                     D_a=float(Da), D_b=float(Db), D_diff=float(Dd), rho_inc=rho,
                                     sigma_diff_K=float(math.sqrt(Dd)),
                                     ratio_diff_to_sqrt2sigma=float(math.sqrt(Dd / (Da + Db)))))
    return rows


def fit_Lcorr(rows):
    """По парам (год) подбор L в rho = exp(-r/L) методом наименьших квадратов (сетка по L)."""
    out = {}
    taus = sorted({(r["tau_s"], r["tau"]) for r in rows})
    Ls = np.logspace(-1, 4, 600)
    for ts, tn in taus:
        pr = [(r["r_km"], r["rho_inc"]) for r in rows if r["tau_s"] == ts and r["season"] == "год"]
        if len(pr) < 3:
            continue
        rr = np.array([p[0] for p in pr])
        rh = np.array([p[1] for p in pr])
        sse = [np.sum((rh - np.exp(-rr / L)) ** 2) for L in Ls]
        k = int(np.argmin(sse))
        out[tn] = dict(L_km=float(Ls[k]), rmse=float(math.sqrt(sse[k] / len(rr))), n_pairs=len(pr),
                       r_min_km=float(rr.min()), r_max_km=float(rr.max()),
                       rho_min=float(rh.min()), rho_max=float(rh.max()))
    return out


def load_isd(usaf):
    recs = []
    for f in sorted(glob.glob(str(DATA / "raw_isd" / "data" / f"{usaf}-99999-*.gz"))):
        with gzip.open(f, "rt", encoding="latin-1") as fh:
            for line in fh:
                if len(line) < 93:
                    continue
                try:
                    t = pd.Timestamp(int(line[15:19]), int(line[19:21]), int(line[21:23]),
                                     int(line[23:25]), int(line[25:27]))
                    val = int(line[87:92])
                except ValueError:
                    continue
                q = line[92]
                if val == 9999 or q not in "01459ACIMPRU" or q == "9":
                    continue
                recs.append((t, val / 10.0))
    s = pd.Series([v for _, v in recs], index=[t for t, _ in recs]).sort_index()
    s = s[~s.index.duplicated()]
    return s


def moscow_pairs():
    st = {"ВДНХ 276120": (55.833, 37.617), "Шереметьево 275155": (55.973, 37.415),
          "Внуково 275185": (55.592, 37.261), "Домодедово 370008": (55.409, 37.906)}
    ser = {}
    for name in st:
        ser[name] = load_isd(name.split()[-1])
    # привязка к часовой сетке: ближайшее наблюдение в окне +-15 мин к целому часу
    grid = pd.date_range("2018-01-01", "2025-08-01", freq="1h")
    wide = pd.DataFrame(index=grid)
    for name, s in ser.items():
        v = s.reindex(grid, method="nearest", tolerance=pd.Timedelta(minutes=15))
        wide[name] = v
    info = {k: dict(n=int(wide[k].notna().sum()), first=str(s.index.min()), last=str(s.index.max()))
            for k, s in ser.items()}
    return wide, st, info


def spatial_stats(info: dict):
    allrows = []
    # --- Хельсинки, 10 мин
    wide, coords = load_helsinki()
    info["helsinki"] = dict(stations=list(wide.columns), n_times=int(len(wide)),
                            coverage={c: float(wide[c].notna().mean()) for c in wide.columns},
                            coords={k: list(v) for k, v in coords.items()})
    lags = {"10 мин": 1, "30 мин": 3, "1 ч": 6, "3 ч": 18, "6 ч": 36, "12 ч": 72, "24 ч": 144}
    rows_h = pair_stats(wide, coords, lags, 600.0, "Хельсинки FMI 10 мин, 2021 (янв, апр, июль, окт)")
    # приращения нельзя брать через разрыв между месяцами: помечаем разрывы NaN-ом
    allrows += rows_h
    info["helsinki_L"] = fit_Lcorr(rows_h)
    # --- пара SURFRAD – ASOS (оценка радиуса корреляции в п. 3.2 статьи) и Москва ISD (в статью не входит, fetch_data.py
    #     этот набор не загружает); отсутствующие ряды пропускаются
    if (DATA / "raw_isd" / "data").exists():
        wide_m, st_m, info_m = moscow_pairs()
        info["moscow_isd"] = info_m
        lags_m = {"1 ч": 1, "3 ч": 3, "6 ч": 6, "12 ч": 12, "24 ч": 24}
        rows_m = pair_stats(wide_m, st_m, lags_m, 3600.0, "Москва ISD 1 ч, 2018-2025")
        allrows += rows_m
        info["moscow_L"] = fit_Lcorr(rows_m)
    if (DATA / "raw_asos1min").exists():
        allrows += bond_vs_kcmi(info)
    return allrows


def load_asos(station="KCMI", year=2021, months=(1, 4, 7, 10), utc_offset_h=6):
    frames = []
    for m in months:
        f = DATA / "raw_asos1min" / f"64060{station}{year}{m:02d}.dat"
        if not f.exists():
            continue
        rec = []
        with open(f, "r", encoding="latin-1") as fh:
            for line in fh:
                mm = re.match(r"\s*\d{5}\w{4}\s+\w+?(\d{12})\d{4}", line)
                if not mm:
                    continue
                tt = re.search(r"(?<![\d.\-])(-?\d+)\s+(-?\d+)\s*$", line)
                if not tt:
                    continue
                lst = pd.Timestamp(mm.group(1)[:4] + "-" + mm.group(1)[4:6] + "-" + mm.group(1)[6:8] + " "
                                   + mm.group(1)[8:10] + ":" + mm.group(1)[10:12])
                rec.append((lst + pd.Timedelta(hours=utc_offset_h), (int(tt.group(1)) - 32.0) * 5.0 / 9.0))
        if rec:
            frames.append(pd.Series([v for _, v in rec], index=[t for t, _ in rec]))
    s = pd.concat(frames).sort_index()
    return s[~s.index.duplicated()]


def bond_vs_kcmi(info):
    asos = load_asos()
    parts = []
    for m in (1, 4, 7, 10):
        s = load_surfrad_month("Bondville_IL", "bon", 2021, m)
        if s is not None:
            parts.append(s)
    bon = pd.concat(parts)
    idx = bon.index
    wide = pd.DataFrame({"SURFRAD Бондвилл": bon, "ASOS KCMI": asos.reindex(idx)})
    wide = wide.reindex(pd.date_range(idx.min(), idx.max(), freq="1min"))  # разрывы между месяцами -> NaN
    wide = clean_segment_df(wide)
    info["bond_kcmi"] = dict(
        distance_km=haversine_km(40.05, -88.37, 40.032, -88.275),
        n_both=int(wide.dropna().shape[0]),
        mean_diff_K=float((wide["ASOS KCMI"] - wide["SURFRAD Бондвилл"]).mean()))
    coords = {"SURFRAD Бондвилл": (40.05, -88.37), "ASOS KCMI": (40.032, -88.275)}
    lags = {"1 мин": 1, "5 мин": 5, "10 мин": 10, "30 мин": 30, "1 ч": 60, "3 ч": 180, "6 ч": 360, "24 ч": 1440}
    rows = pair_stats(wide, coords, lags, 60.0, "Бондвилл SURFRAD – KCMI ASOS 1 мин, 2021")
    # поправка на квантование ASOS (целые °F): дисперсия равномерного шума (5/9)^2/12 на отсчёт; приращение содержит 2 отсчёта
    q_var = 2.0 * (5.0 / 9.0) ** 2 / 12.0
    for r in rows:
        r["D_diff_corr_quant"] = max(r["D_diff"] - q_var, 0.0)
        r["D_b_corr_quant"] = max(r["D_b"] - q_var, 0.0)
    info["asos_quantization_var_K2"] = q_var
    return rows


def clean_segment_df(df):
    return df.interpolate(limit=10, limit_area="inside")


# ---------------------------------------------------------------- вывод таблиц
# ---------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", choices=["moscow", "surfrad", "spatial", "all"], default="all")
    args = ap.parse_args()
    info: dict = dict(
        tau_c_base_s=TAU_C_BASE, tau_c_fast_s=TAU_C_FAST, tau_c_slow_s=TAU_C_SLOW,
        tau_underground_empirical_s=TAU_UG_EMP, soils=SOILS, etsi_rate_Kmin=ETSI_RATE)
    col = Collector()
    if args.only in ("moscow", "all"):
        moscow_stats(col, info)
    if args.only in ("surfrad", "all"):
        surfrad_stats(col, info)
    rows = col.rows()
    for r in rows:
        if r["regime"] == "воздух" and r["source"].startswith("SURFRAD"):
            r["sigma_K_corr_quant"] = math.sqrt(max(r["D_K2"] - SURFRAD_QUANT_VAR, 0.0))
    if rows:
        pd.DataFrame(rows).to_csv(OUT_CSV, index=False, encoding="utf-8-sig", float_format="%.6g")
        info["air_extrapolation"] = air_extrapolation(rows)
    if args.only in ("spatial", "all"):
        sp = spatial_stats(info)
        pd.DataFrame(sp).to_csv(OUT_SPATIAL, index=False, encoding="utf-8-sig", float_format="%.6g")
    OUT_JSON.write_text(json.dumps(info, ensure_ascii=False, indent=1), encoding="utf-8")
    print("Готово:", OUT_CSV, OUT_SPATIAL, OUT_JSON, sep="\n  ")


if __name__ == "__main__":
    main()
