# -*- coding: utf-8 -*-
"""Законы sigma_dT(tau) по режимам температуры (воздух, воздушный кабель, подземный кабель) и сводная статистика по единицам разброса.
Читает производные таблицы data/derived/D_T_tau.csv и sigma_units.csv; сырых данных не требует."""
from __future__ import annotations

import numpy as np
import pandas as pd

import real_regimes as rr
from paths import DERIVED


def stats(vals):
    v = np.asarray([x for x in vals if np.isfinite(x)], float)
    return dict(median=float(np.median(v)), p05=float(np.percentile(v, 5)), p95=float(np.percentile(v, 95)),
                min=float(v.min()), max=float(v.max()), n=int(len(v)))


def load_pooled():
    df = pd.read_csv(DERIVED / "D_T_tau.csv", encoding="utf-8-sig")
    return df


def build_laws(df, units):
    """Законы sigma_dT(tau) по режимам: центральный (все данные) и по единицам разброса."""
    out = {}
    # --- воздух: степенной закон, подгонка по D_T_tau.csv (SURFRAD оба участка, год, sigma с поправкой на квантование)
    a = df[(df.regime == "воздух") & (df.source == "SURFRAD оба участка") & (df.season == "год")].sort_values("tau_s")
    a = a[(a.tau_s >= 60) & (a.tau_s <= 3600)]
    fit = rr.fit_power_law(a.tau_s, a.sigma_K_corr_quant)
    fit_site = {}
    for site in ("SURFRAD Бондвилл IL", "SURFRAD Пенн-Стейт PA"):
        b = df[(df.regime == "воздух") & (df.source == site) & (df.season == "год")]
        b = b[(b.tau_s >= 60) & (b.tau_s <= 3600)]
        fit_site[site] = rr.fit_power_law(b.tau_s, b.sigma_K_corr_quant)
    m = df[(df.regime == "воздух") & (df.source.str.startswith("Москва")) & (df.season == "год")]
    fit_msk_hi = rr.fit_power_law(m.tau_s, m.sigma_K, 3600, 86400)
    # q99 для консервативного варианта
    out["воздух"] = dict(
        central=rr.PowerLaw(fit["c"], fit["p"], tau_lo=60.0, tau_hi=3600.0, name="воздух"),
        fit=fit, fit_by_site=fit_site, fit_moscow_1h_24h=fit_msk_hi, units={})
    for u, g in units[units.regime == "воздух"].groupby("unit"):
        f = rr.fit_power_law(g.tau_s, g.sigma_K)
        out["воздух"]["units"][u] = dict(law=rr.PowerLaw(f["c"], f["p"], 60.0, 3600.0), fit=f)
    # --- воздушный кабель (тепловая инерция tau_c): таблица log-log
    for key, tag in (("кабель_366с", "tau_c=366 с"), ("кабель_732с", "tau_c=732 с")):
        c = df[(df.regime == f"воздушный кабель {tag}") & (df.source == "SURFRAD оба участка") & (df.season == "год")]
        c = c[c.tau_s <= 3600]
        out[key] = dict(central=rr.TableLaw(c.tau_s.values, c.sigma_K.values, name=key), units={})
        for u, g in units[units.regime == key].groupby("unit"):
            out[key]["units"][u] = dict(law=rr.TableLaw(g.tau_s.values, g.sigma_K.values, name=key))
    # --- подземный кабель: линейный закон sigma = k*tau, k – подгонка; свободная подгонка p – контроль линейности
    for soil, tag in (("грунт_базовый", "подземный_базовый"), ("грунт_консервативный", "подземный_консервативный"),
                      ("грунт_медленный", "подземный_медленный"), ("грунт_эмпирический", "подземный_эмпирический")):
        pref = "подземный кабель эмпирический" if soil == "грунт_эмпирический" else "подземный кабель " + soil
        sel = df[df.regime.str.startswith(pref) & (df.season == "год")]
        sel = sel.sort_values("tau_s")
        fl = rr.fit_power_law(sel.tau_s, sel.sigma_K, 60, 86400)
        k = rr.fit_linear_coefficient(sel.tau_s, sel.sigma_K, 60, 10800)
        out[tag] = dict(central=rr.LinearLaw(k, tau_lo=1.0, tau_hi=86400.0, name=tag), fit_free=fl, k_K_per_s=k,
                        v_eq_K_per_min=2 * k * 60, units={})
        for u, g in units[units.regime == "подземный_" + soil].groupby("unit"):
            gg = g[(g.tau_s >= 60) & (g.tau_s <= 10800)]
            ku = rr.fit_linear_coefficient(gg.tau_s, gg.sigma_K)
            fu = rr.fit_power_law(g.tau_s, g.sigma_K, 60, 86400)
            out[tag]["units"][u] = dict(law=rr.LinearLaw(ku, 1.0, 86400.0), fit=fu, k=ku)
    return out
