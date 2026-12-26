# -*- coding: utf-8 -*-
"""Расчеты к пп. 4.1–4.6 статьи, не вошедшие в другие скрипты (интегральная модель, core_integral.py). Части:
correlation – вклад корреляции между ветвями и частично независимый нагрев (п. 4.2);
geometry – смещение точки разветвления и регулярное размещение узлов (п. 4.2), равные амплитуды при ell = 100 м;
direct – отдельные прямые трассы вместо общей магистрали при разных ell и расстояниях (п. 4.3);
simple – оценки по формулам: два кластера с независимыми магистралями, открытый ввод 10 м, совместные условия (п. 4.6);
pmd – поляризационная модовая дисперсия в одноярусной схеме (п. 4.5);
air – изменение показателя преломления воздуха на радиотрассах кластера (п. 4.6), формула (6) ITU-R P.453-14;
series – медианы интервалов по рядам температуры при других критических отклонениях (пп. 4.4–4.6);
point – почему точечная модель занижает интервал кластера: ковариации, затем собственные дисперсии (п. 4.2);
scaling – одноярусная схема радиусом 2,5 км и кластер при радиусе корреляции меньше 100 м (пп. 4.2, 4.4);
measured – сопоставление с измерениями: летние приращения температуры грунта за 14 сут, дрейф воздушной петли 153,6 км (пп. 4.4, 4.5);
series, measured и время в частях simple и air требуют сырых рядов: python fetch_data.py --sets meteostat surfrad.
Запуск: python scripts/revision_checks.py <часть>, число процессов – переменная PROCS (по умолчанию 2)
Выход: revision_checks_<часть>.json в ZHRE_OUT."""
import _bootstrap  # noqa: F401
import sys, os, json, math
import numpy as np
from multiprocessing import Pool
from scipy.optimize import brentq
from paths import OUT as OUT_DIR, scale
from core_integral import C_PHI, V_ETSI, cluster_ens_xy, kmat_integral
from percentile_sensitivity import qmat_from_K
from cluster import H_REL_M, GAMMA_DB_KM

N = 8; IU = np.triu_indices(N, 1); EYE = np.eye(N); F0 = 136e9
SEED = {"кластер": 101, "одноярусная": 11}


def kpart(a):
    E, ell, k = a; return kmat_integral(E, ell, k, "B")


def kmat(E, ell, pool, k=1.4):
    ix = np.array_split(np.arange(E["n"]), 32)
    return np.concatenate(pool.map(kpart, [(dict(r=E["r"][i], th=E["th"][i], N=N, n=len(i)), ell, k) for i in ix], chunksize=1))


def ensemble(name, n, amp, hub=0.0):
    """первые n из 100 000 конфигураций статьи; hub – смещение точки разветвления от центра круга, км (амплитуды прежние)"""
    E = cluster_ens_xy(N, .1 if name == "кластер" else 5., 100000, SEED[name])
    E = {k: (v[:n] if isinstance(v, np.ndarray) else v) for k, v in E.items()}; E["n"] = n
    a = E["a"] if amp else np.ones((n, N)); w = a / a.sum(1, keepdims=True)
    if hub: x = E["x"] + hub; E["r"], E["th"] = np.hypot(x, E["y"]), np.arctan2(E["y"], x)
    return E, w


def tau95(K, w, var=None):
    """интервал по 95-му процентилю потери 1 дБ, с; var – не зависящая от времени дисперсия независимой ошибки узла, рад^2"""
    q = qmat_from_K(K)[:, IU[0], IU[1]]; w2 = (w ** 2).sum(1); ww = 2 * w[:, IU[0]] * w[:, IU[1]]
    if var is not None: ww = ww * np.exp(-.5 * (var[:, IU[0]] + var[:, IU[1]]))
    L = lambda s: float(np.percentile(-10 * np.log10(w2 + (ww * np.exp(-.5 * (C_PHI * s) ** 2 * q)).sum(1)), 95)) - 1
    return 2 * math.exp(brentq(lambda x: L(math.exp(x)), math.log(1e-6), math.log(30.), xtol=1e-8)) / V_ETSI


def budget(d_km):
    a = 1 / d_km * 10 ** (-GAMMA_DB_KM * d_km / 20); return a / a.sum(1, keepdims=True)


def air_steps(hours=72):
    """СКО приращения температуры воздуха за 1…hours ч для каждого сезона каждого года, ряд Москва (ВДНХ)"""
    import pandas as pd, temperature_stats as ts
    s = ts.load_meteostat(); g = pd.date_range(s.index[0], s.index[-1], freq="1h"); x = s.reindex(g).interpolate(limit_direction="both").values.astype(float)
    sea, yr = ts.season_idx(g.month.values), g.year.values; D = [np.r_[x[h:] - x[:-h], np.full(h, np.nan)] for h in range(1, hours + 1)]
    M = [(yr == a) & (sea == q) for a in np.unique(yr) for q in range(4)]
    return [np.r_[0, [math.sqrt(np.nanmean(d[m] ** 2)) for d in D]] for m in M if m.sum() >= 300]


def reach(rows, lim):
    """время первого достижения порога lim, ч"""
    t = []
    for v in rows:
        i = int(np.argmax(v >= lim)); t.append(i - 1 + (lim - v[i - 1]) / (v[i] - v[i - 1]) if v.max() >= lim else np.inf)
    t = np.array(t)
    return dict(порог_К=lim, медиана_ч=float(np.median(t)), p5=float(np.percentile(t, 5, method="lower")), p95=float(np.percentile(t, 95, method="higher")), сезонов=len(t))


def correlation(pool):
    out = {}; n = scale(100000)
    E, w = ensemble("кластер", n, True); K = kmat(E, .5, pool)
    out["кластер, все ковариации"] = tau95(K, w); out["кластер, без ковариаций между ветвями"] = tau95(K * EYE, w)
    for p in (.1, .25): out[f"кластер, независимая доля дисперсии {p:g}"] = tau95((1 - p) * K + p * K * EYE, w)
    E, w = ensemble("одноярусная", n, False)
    for l in (.5, 2.):
        K = kmat(E, l, pool); out[f"одноярусная, ell={l:g} км, все ковариации"] = tau95(K, w); out[f"одноярусная, ell={l:g} км, без ковариаций между ветвями"] = tau95(K * EYE, w)
    return out


def geometry(pool):
    out = {}; n = scale(100000)
    for h in (.05, .1): E, w = ensemble("кластер", n, True, h); out[f"точка разветвления смещена на {h*1000:.0f} м"] = tau95(kmat(E, .5, pool), w)
    ring = lambda m: 2 * np.pi * np.arange(m) / m
    for nm, r, t in (("один узел в центре, семь на окружности", np.r_[1e-6, np.full(7, .1)], np.r_[0, ring(7)]), ("восемь узлов на окружности", np.full(8, .1), ring(8))):
        x, y = r * np.cos(t), r * np.sin(t); g = np.random.default_rng(1); ru, tu = .1 * np.sqrt(g.random(n)), 2 * np.pi * g.random(n)
        d = np.sqrt((x - (ru * np.cos(tu))[:, None]) ** 2 + (y - (ru * np.sin(tu))[:, None]) ** 2 + (H_REL_M / 1000) ** 2)
        K = kmat_integral(dict(r=r[None], th=t[None], N=N, n=1), .5, 1.4, "B"); out[nm] = tau95(np.repeat(K, n, 0), budget(d))
    E, w = ensemble("кластер", scale(20000), False)
    for l in (.1, .5): out[f"кластер, равные амплитуды, ell={l*1000:.0f} м, критическое отклонение, мК"] = tau95(kmat(E, l, pool), w) * V_ETSI / 2 * 1000
    return out


def direct(pool):
    out = {}
    for l, L0 in ((.5, 5.), (2., 5.), (5., 5.), (.5, 1.), (.5, 2.)):      # L0 – длина кабеля до центра кластера, км
        n = scale(100000 if (l, L0) == (.5, 5.) else 20000)
        E, w = ensemble("кластер", n, True); t0 = tau95(kmat(E, l, pool), w)
        E, w = ensemble("кластер", n, True, L0 / 1.4); t1 = tau95(kmat(E, l, pool), w)
        out[f"ell={l:g} км, расстояние {L0:g} км"] = dict(общее_волокно=t0, отдельные_трассы=t1, отношение=t0 / t1)
    return out


def simple(pool):
    c = C_PHI; x = math.sqrt(-2 * math.log(2 * 10 ** -.1 - 1)); g = math.sqrt(2 * (10 - 1 + math.exp(-10))) / 10      # усреднение вдоль 5 км при ell = 500 м
    s = x / (c * 5 * 2 ** .5); lim = math.sqrt(-math.log((10 ** -.1 - 1 / 8) / (7 / 8))) / (c * .01); rows = air_steps()
    return {"два кластера, магистрали 5 км": dict(порог_рад=x, без_усреднения_с=2 * s / V_ETSI, с_усреднением_с=2 * s / g / V_ETSI),
            "ввод 10 м, независимые изменения": reach(rows, lim), "ввод 10 м, расстояние 100 м, ell=500 м": reach(rows, lim / math.sqrt(1 - math.exp(-.1 / .5))),
            # удвоенный коэффициент и sigma = v tau: каждое условие сокращает интервал вдвое; 40,809 и 1,133 с – outage_probability.py
            "совместные условия, с": dict(кластер=40.809 / 4, одноярусная=1.133 / 4)}


def pmd(pool):
    E, w = ensemble("одноярусная", scale(100000), False); K = kmat(E, .5, pool)
    return {f"{c:g} пс/км^0,5": tau95(K, w, (2 * math.pi * F0 * 1e-12 * c) ** 2 * 1.4 * E["r"]) for c in (0., .1, .2)}


def air(pool):
    out = {}; k = 2 * math.pi * F0 / 299792458.; n = scale(100000); refr = lambda P, T, e: 77.6 * P / T - 5.6 * e / T + 3.75e5 * e / T ** 2
    for seed in (101, 7):
        g = np.random.default_rng(seed); r, th = 100 * np.sqrt(g.random((n, N))), 2 * np.pi * g.random((n, N)); ru, tu = 100 * np.sqrt(g.random(n)), 2 * np.pi * g.random(n)
        d = np.sqrt((r * np.cos(th) - (ru * np.cos(tu))[:, None]) ** 2 + (r * np.sin(th) - (ru * np.sin(tu))[:, None]) ** 2 + H_REL_M ** 2); w = budget(d / 1000)
        dd = (d[:, :, None] - d[:, None, :]) ** 2; ww = w[:, :, None] * w[:, None, :]      # общее для всех радиотрасс гауссовское приращение, средняя мощность
        L = lambda x: np.percentile(-10 * np.log10((ww * np.exp(-.5 * (k * x * 1e-6) ** 2 * dd)).sum((1, 2))), 95) - 1
        out[f"СКО приращения показателя преломления, 10^-6, зерно {seed}"] = brentq(L, .1, 20)
    dN = out["СКО приращения показателя преломления, 10^-6, зерно 101"]; T, h = 288.15, .01; e = .6 * 6.1121 * math.exp((18.678 - 15 / 234.5) * 15 / (257.14 + 15))      # 15 °C, влажность 60 %
    gt, ge = (refr(1013, T + h, e) - refr(1013, T - h, e)) / (2 * h), (refr(1013, T, e + h) - refr(1013, T, e - h)) / (2 * h)
    out["изменение давления водяного пара, гПа"] = dN / ge; out["изменение температуры воздуха"] = reach(air_steps(), dN / abs(gt)); return out


def series(pool):
    import pandas as pd, temperature_stats as ts
    from scipy.interpolate import CubicSpline
    h = V_ETSI / 2      # К на 1 с испытательного режима: sigma = v tau / 2
    TAU = {"базовый": 80.43608, "радиус корреляции 100 м": 66.90036, "мгновенная потеря": 40.809, "удвоенный коэффициент": 80.43608 / 2, "удвоенный коэффициент и мгновенная потеря": 40.809 / 2, "порог 0,5 дБ": 55.43999,
           "порог 2 дБ": 120.53169, "порог 3 дБ": 158.04709, "независимы 25 % дисперсии": 58.33700, "отдельные волокна, 1,5 %": 42.51955,
           "одноярусная": 1.797245, "одноярусная, удвоенный коэффициент": 1.797245 / 2}
    SIG = {k: v * h for k, v in TAU.items()}; out = {}

    def cross(tau, sig, s):
        m = np.maximum.accumulate(sig)
        if s <= m[0]: return tau[0] * s / m[0]
        if s > m[-1]: return np.inf
        b = int(np.searchsorted(m, s)); a = b - 1
        return tau[b] if m[b] == m[a] else math.exp(math.log(tau[a]) + math.log(s / m[a]) / math.log(m[b] / m[a]) * math.log(tau[b] / tau[a]))
    LM = np.array([1, 2, 3, 4, 5, 6, 8, 10, 12, 15, 20, 25, 30, 40, 50, 60, 75, 90, 120, 150, 180, 240, 300, 360, 480, 600, 720, 960, 1200, 1440]); SUB = np.array([1., 2., 5., 10., 20., 30., 45.])
    S = [ts.load_surfrad_month(d, p, y, m) for d, p in (("Bondville_IL", "bon"), ("Penn_State_PA", "psu")) for y in (2021, 2022) for m in (1, 4, 7, 10)]
    for tc in (120., 730.):
        U = {k: [] for k in SIG}; hour = []
        for s in S:
            x = ts.clean_segment(s).values.astype(float); bad = ~np.isfinite(x)
            y = ts.first_order_filter(pd.Series(x).interpolate(limit_direction="both").values, 60., tc); y[:120] = np.nan
            for i in np.flatnonzero(bad): y[i:i + 120] = np.nan
            ok = np.isfinite(y); seg = np.flatnonzero(np.diff(np.r_[0, ok.astype(int), 0])); acc = np.zeros(len(SUB)); n = 0; t = np.arange(len(y)) * 60.
            for a, b in zip(seg[::2], seg[1::2]):
                if b - a < 30: continue
                cs = CubicSpline(t[a:b], y[a:b]); acc += [np.sum((cs(t[a:b - 1] + u) - y[a:b - 1]) ** 2) for u in SUB]; n += b - a - 1
            tau, sig = np.r_[SUB, LM * 60.], np.r_[np.sqrt(acc / n), [math.sqrt(np.nanmean(ts.inc(y, L) ** 2)) for L in LM]]
            for k, v in SIG.items(): U[k].append(cross(tau, sig, v))
            hr = pd.DatetimeIndex(s.index).hour.values if len(s) == len(y) else (np.arange(len(y)) // 60) % 24; L0 = LM[LM <= 240]; best = []
            D = [np.r_[y[L:] - y[:-L], np.full(L, np.nan)] ** 2 for L in L0]
            for q in range(24): best.append(cross(L0 * 60., np.array([math.sqrt(np.nanmean(d[hr == q])) for d in D]), SIG["базовый"]))
            hour.append(min(best))
        out[f"воздушный кабель, {tc:.0f} с, медианы, мин"] = {**{k: float(np.median(v)) / 60 for k, v in U.items()}, "базовый, час суток с наименьшим интервалом": float(np.median(hour)) / 60}
    s = ts.load_meteostat(); g = pd.date_range(s.index[0], s.index[-1], freq="1h"); xf = s.reindex(g).interpolate(limit_direction="both").values.astype(float); cut = 90 * 24; sl = slice(cut, len(g) - cut)
    sea, yr = ts.season_idx(g.month.values)[sl], g.year.values[sl]; LH = np.unique(np.r_[np.round(np.geomspace(1, 24 * 60, 90)).astype(int), 3, 24, 36, 48, 72, 336])
    for name in ("грунт_консервативный", "грунт_базовый"):
        p = ts.SOILS[name]; y = ts.soil_filter(xf, 3600., p["kappa"], p["z"])[sl]; M = len(y); cs = CubicSpline(np.arange(M) * 3600., y); sub = np.array([60., 300., 600., 1800.])
        ds = [np.r_[cs(np.arange(M - 1) * 3600. + u) - y[:-1], np.nan] for u in sub] + [np.r_[ts.inc(y, L), np.full(L, np.nan)] for L in LH]; tau = np.r_[sub, LH * 3600.]; U = {k: [] for k in SIG}
        for a in np.unique(yr):
            for q in range(4):
                m = (yr == a) & (sea == q)
                if m.sum() < 300: continue
                keep = np.array([np.isfinite(d[m]).sum() >= 300 for d in ds]); sg = np.array([math.sqrt(np.nanmean(d[m] ** 2)) for d, z in zip(ds, keep) if z])
                for k, v in SIG.items(): U[k].append(cross(tau[keep], sg, v))
        out[f"подземный кабель, {name}, медианы, ч"] = {k: float(np.median(v)) / 3600 for k, v in U.items()}
    return out


def point(pool):
    E, w = ensemble("кластер", scale(100000), False); K = kmat(E, .5, pool); i, j = IU; L = 1.4 * E["r"]
    x, y = E["r"] * np.cos(E["th"]), E["r"] * np.sin(E["th"]); P = np.exp(-np.hypot(x[:, :, None] - x[:, None, :], y[:, :, None] - y[:, None, :]) / .5) * L[:, :, None] * L[:, None, :]
    M = np.where(EYE.astype(bool), P, K)      # точечные собственные дисперсии, ковариации по (6)

    def mean_tau(C):
        q = qmat_from_K(C)[:, i, j]; f = lambda s: -10 * math.log10(1 / N + 2 / N ** 2 * np.exp(-.5 * (C_PHI * s) ** 2 * q).sum(1).mean()) - 1
        return 2 * math.exp(brentq(lambda x: f(math.exp(x)), math.log(1e-6), math.log(30.), xtol=1e-8)) / V_ETSI
    a, b, c = mean_tau(P), mean_tau(M), mean_tau(K)
    return {"точечная модель, с": a, "ковариации по (6), с": b, "интегральная модель, с": c, "ковариации": b / a, "затем собственные дисперсии": c / b, "вместе": c / a}


def scaling(pool):
    out = {}
    for R in (5., 2.5):
        E = cluster_ens_xy(N, R, 100000, SEED["одноярусная"]); n = scale(20000); E = {k: (v[:n] if isinstance(v, np.ndarray) else v) for k, v in E.items()}; E["n"] = n
        out[f"одноярусная, R = {R:g} км"] = tau95(kmat(E, .5, pool), np.full((n, N), 1 / N))
    E, w = ensemble("кластер", scale(100000), True)
    for ell in (.1, .07, .05, .02): out[f"кластер, ell = {ell * 1000:.0f} м"] = tau95(kmat(E, ell, pool), w)
    return out


def measured(pool):
    import pandas as pd, temperature_stats as ts
    from scipy.interpolate import CubicSpline
    al = 39.; g = lambda x: math.sqrt(2 * (x - 1 + math.exp(-x))) / x      # пс/(км К), корень из (7)
    s = ts.load_meteostat(); G = pd.date_range(s.index[0], s.index[-1], freq="1h"); x = s.reindex(G).interpolate(limit_direction="both").values.astype(float); cut = 90 * 24; sl = slice(cut, len(G) - cut)
    mo = G.month.values[sl]; H = 14 * 24; su = np.isin(mo[:-H], (6, 7, 8)) & np.isin(mo[H:], (6, 7, 8)); out = {}
    for name in ("грунт_базовый", "грунт_консервативный"):
        p = ts.SOILS[name]; y = ts.soil_filter(x, 3600., p["kappa"], p["z"])[sl]; d = np.abs(y[H:] - y[:-H]) * al
        out[f"{name}, 14 сут, пс/км, 5 / 50 / 95 %"] = {"лето": np.percentile(d[su], (5, 50, 95)).tolist(), "все сезоны": np.percentile(d, (5, 50, 95)).tolist(), "лето, усреднение на 8,5 км": (np.percentile(d[su], (5, 50, 95)) * g(17.)).tolist()}
    U = np.array([1.6, 13., 100.])
    for tc in (120., 730.):
        A = []
        for st, pr in (("Bondville_IL", "bon"), ("Penn_State_PA", "psu")):
            for yr in (2021, 2022):
                for m in (1, 4, 7, 10):
                    v = ts.clean_segment(ts.load_surfrad_month(st, pr, yr, m)).values.astype(float); bad = ~np.isfinite(v)
                    y = ts.first_order_filter(pd.Series(v).interpolate(limit_direction="both").values, 60., tc); y[:120] = np.nan
                    for i in np.flatnonzero(bad): y[i:i + 120] = np.nan
                    ok = np.isfinite(y); seg = np.flatnonzero(np.diff(np.r_[0, ok.astype(int), 0])); t = np.arange(len(y)) * 60.; acc = np.zeros(len(U)); n = 0
                    for a, b in zip(seg[::2], seg[1::2]):
                        if b - a < 30: continue
                        cs = CubicSpline(t[a:b], y[a:b]); q = t[a:b - 2]; acc += [np.sum((cs(q + u) - cs(q)) ** 2) for u in U]; n += len(q)
                    A.append(np.sqrt(acc / n))
        med = np.median(A, 0)
        for u, v in zip(U, med): out[f"тепловой дрейф петли 2 x 76,8 км, {tc:.0f} с, лаг {u:g} с, пс"] = {f"ell = {l:g} км": v * al * 153.6 * g(76.8 / l) for l in (.5, 2., 6.)}
    for u, sy in ((1.6, 2e-11), (13., 4.5e-12), (100., 1e-12)):      # Gozzard et al. 2017, рис. 3, петля 153,6 км, для 100 с порядок величины
        d = sy * u * 1e12; out[f"измерено на петле за {u:g} с, пс"] = d
        for nm, L in (("5 км", 5.), ("140 м", .14)): out[f"перенос на ветвь {nm} за {u:g} с, пс"] = [d / 2 * math.sqrt(L / 76.8), d * math.sqrt(L / 153.6)]
    return out


PARTS = dict(correlation=correlation, geometry=geometry, direct=direct, simple=simple, pmd=pmd, air=air, series=series, point=point, scaling=scaling, measured=measured)
if __name__ == "__main__":
    for what in sys.argv[1:] or ["нет части"]:
        if what not in PARTS: sys.exit("части: " + ", ".join(PARTS))
        with Pool(int(os.environ.get("PROCS", 2))) as pool: res = PARTS[what](pool)
        json.dump(res, open(OUT_DIR / f"revision_checks_{what}.json", "w", encoding="utf8"), ensure_ascii=False, indent=1); print(what, json.dumps(res, ensure_ascii=False, indent=1), flush=True)
