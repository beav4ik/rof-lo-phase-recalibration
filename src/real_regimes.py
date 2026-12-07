# -*- coding: utf-8 -*-
"""
real_regimes.py – ядро расчёта: интервал перекалибровки при реальных приращениях температуры.

Идея. Модель статьи (fast_mc.Ensemble.dG_samples) зависит от температуры только через среднеквадратичное
отклонение температуры в точке sigma_T (в коде dT_scale = v*t, sigma_T = dT_scale/2) и через L_corr.
Поэтому для заданных волокна (alpha), порога потери и L_corr существует одно критическое значение
sigma*(L_corr): mean dG(sigma*) = порог. Геометрия, фазовый шум и перевод в потерю усиления НЕ менялись:
берётся тот же Ensemble и тот же критический корень (sensitivity_model.critical_dT), sigma* = dT*/2.
Интервал перекалибровки tau* – корень уравнения   sigma_dT(tau*) = sigma*(L_corr(tau*)),
где sigma_dT(tau) – среднеквадратичное приращение температуры за время tau по данным о температуре
(вместо sigma_T = v*t/2 в разделе 4.2 статьи). Для ETSI sigma_dT = v*tau/2 и tau* = 2*sigma*/v.

Законы sigma_dT(tau):
  PowerLaw   sigma = c * tau^p          (воздух; подгонка по структурной функции D_T)
  LinearLaw  sigma = v * tau / 2        (ETSI; подземный кабель – там p ~ 1 по данным)
  TableLaw   кусочно-степенная интерполяция по log-log таблице данных (воздушный кабель с тепловой инерцией;
             вне таблицы – продолжение по крайнему наклону, флаг extrapolated)
Единицы: tau в секундах, sigma в кельвинах.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np
from scipy.optimize import brentq

from fast_mc import RATE_ETSI            # 0,5 °C/мин в °C/с
from sensitivity_model import critical_dT

ALPHA_SMF = 39.0     # пс/км/К
ALPHA_TS = 3.7       # пс/км/К
F_HZ = 136e9
V_ETSI_K_PER_S = RATE_ETSI


# --------------------------------------------------------------------------- законы sigma_dT(tau)
def fit_power_law(tau_s, sigma_K, tau_min=None, tau_max=None):
    """МНК в log-log: ln sigma = ln c + p ln tau по точкам tau_min <= tau <= tau_max (sigma > 0).
    Возвращает dict(c, p, rms_ln – СКО невязки ln sigma, n, tau_lo, tau_hi)."""
    t = np.asarray(tau_s, float)
    s = np.asarray(sigma_K, float)
    m = np.isfinite(t) & np.isfinite(s) & (s > 0) & (t > 0)
    if tau_min is not None:
        m &= t >= tau_min
    if tau_max is not None:
        m &= t <= tau_max
    if m.sum() < 2:
        raise ValueError("для подгонки нужно не менее двух точек")
    x, y = np.log(t[m]), np.log(s[m])
    A = np.vstack([np.ones_like(x), x]).T
    (lnc, p), *_ = np.linalg.lstsq(A, y, rcond=None)
    res = y - (lnc + p * x)
    dof = max(int(m.sum()) - 2, 1)
    return dict(c=float(math.exp(lnc)), p=float(p), rms_ln=float(math.sqrt(np.sum(res ** 2) / dof)),
                n=int(m.sum()), tau_lo=float(t[m].min()), tau_hi=float(t[m].max()))


def fit_linear_coefficient(tau_s, sigma_K, tau_min=None, tau_max=None):
    """Подгонка sigma = k*tau (p = 1 зафиксировано): ln k = среднее (ln sigma - ln tau). Возвращает k (К/с)."""
    t = np.asarray(tau_s, float)
    s = np.asarray(sigma_K, float)
    m = np.isfinite(t) & np.isfinite(s) & (s > 0) & (t > 0)
    if tau_min is not None:
        m &= t >= tau_min
    if tau_max is not None:
        m &= t <= tau_max
    return float(math.exp(np.mean(np.log(s[m]) - np.log(t[m]))))


@dataclass
class PowerLaw:
    c: float
    p: float
    tau_lo: float = 0.0          # границы данных, по которым выполнена подгонка (для флага экстраполяции)
    tau_hi: float = math.inf
    name: str = "power"

    def sigma(self, tau):
        return self.c * np.power(tau, self.p)

    def inverse(self, sig):
        return float((sig / self.c) ** (1.0 / self.p))

    def in_range(self, tau):
        return self.tau_lo <= tau <= self.tau_hi


def LinearLaw(k_K_per_s: float, tau_lo=0.0, tau_hi=math.inf, name="linear"):
    """sigma = k*tau, k = v/2 (v – эквивалентный темп, К/с)."""
    return PowerLaw(c=float(k_K_per_s), p=1.0, tau_lo=tau_lo, tau_hi=tau_hi, name=name)


def etsi_law(v_K_per_min: float = 0.5):
    """sigma_T = v*t/2 как в разделе 4.2 статьи."""
    return LinearLaw(v_K_per_min / 60.0 / 2.0, name="ETSI")


class TableLaw:
    """Кусочно-степенная (log-log) интерполяция таблицы (tau, sigma); sigma(tau) не убывает."""

    def __init__(self, tau, sigma, name="table"):
        self.name = name
        t = np.asarray(tau, float)
        s = np.asarray(sigma, float)
        ok = np.isfinite(s) & (s > 0) & np.isfinite(t) & (t > 0)
        t, s = t[ok], s[ok]
        o = np.argsort(t)
        t, s = t[o], s[o]
        s = np.maximum.accumulate(s)
        self.tau, self.sig_arr = t, s
        self.lnt, self.lns = np.log(t), np.log(s)
        self.tau_lo, self.tau_hi = float(t[0]), float(t[-1])

    def _slope(self, i0, i1):
        dx = self.lnt[i1] - self.lnt[i0]
        return (self.lns[i1] - self.lns[i0]) / dx if dx > 0 else 1.0

    def sigma_at(self, tau):
        x = math.log(tau)
        if x <= self.lnt[0]:
            return float(math.exp(self.lns[0] + self._slope(0, 1) * (x - self.lnt[0])))
        if x >= self.lnt[-1]:
            return float(math.exp(self.lns[-1] + self._slope(-2, -1) * (x - self.lnt[-1])))
        return float(math.exp(np.interp(x, self.lnt, self.lns)))

    def sigma(self, tau):
        return self.sigma_at(float(tau))

    def inverse(self, sig):
        y = math.log(sig)
        # строго возрастающий участок для interp: убираем повторы sigma
        uy, idx = np.unique(self.lns, return_index=True)
        ux = self.lnt[idx]
        if y <= uy[0]:
            sl = (uy[1] - uy[0]) / (ux[1] - ux[0])
            return float(math.exp(ux[0] + (y - uy[0]) / sl))
        if y >= uy[-1]:
            sl = (uy[-1] - uy[-2]) / (ux[-1] - ux[-2])
            return float(math.exp(ux[-1] + (y - uy[-1]) / sl))
        return float(math.exp(np.interp(y, uy, ux)))

    def in_range(self, tau):
        return self.tau_lo <= tau <= self.tau_hi


# --------------------------------------------------------------------------- критическое sigma*(L_corr)
def sigma_star(E, threshold_db, alpha, f_hz=F_HZ, osc="photonic"):
    """Критическое среднеквадратичное отклонение температуры в точке, К: mean dG(sigma*) = порог.
    Это dT*/2 из sensitivity_model.critical_dT (dT_scale = 2 sigma_T)."""
    return 0.5 * critical_dT(E, threshold_db, alpha, f_hz, osc)


class SigmaStarTable:
    """Таблица sigma*(L_corr) для набора (alpha, порог) на сетке L_corr; промежуточные значения – log-log интерполяция."""

    def __init__(self, lc_km, values):
        self.lc = np.asarray(lc_km, float)
        self.val = np.asarray(values, float)
        self.llc, self.lval = np.log(self.lc), np.log(self.val)

    def __call__(self, lc_km):
        x = math.log(min(max(lc_km, self.lc[0]), self.lc[-1]))
        return float(math.exp(np.interp(x, self.llc, self.lval)))


class LcorrOfTau:
    """L_corr(tau) по данным о температуре: точки (tau_s, L_km), log-log интерполяция, вне диапазона – константа
    (вниз – значение на самой короткой точке: меньше L_corr = более независимые узлы = консервативно)."""

    def __init__(self, tau_s, l_km):
        o = np.argsort(tau_s)
        self.lt = np.log(np.asarray(tau_s, float)[o])
        self.ll = np.log(np.asarray(l_km, float)[o])

    def __call__(self, tau):
        return float(math.exp(np.interp(math.log(tau), self.lt, self.ll)))


# --------------------------------------------------------------------------- решение уравнения интервала
def solve_interval(law, sig_star):
    """tau*: sigma_dT(tau*) = sig_star при постоянном L_corr (sig_star – число). Возвращает (tau_s, extrapolated)."""
    tau = law.inverse(sig_star)
    return tau, (not law.in_range(tau))


def solve_interval_coupled(law, sigstar_fn, lc_of_tau, lo=1e-3, hi=1e7):
    """tau*: sigma_dT(tau) = sigma*(L_corr(tau)); sigstar_fn(L_km) -> sigma*, lc_of_tau(tau_s) -> L_km.
    Решение brentq по ln tau; функция sigma_dT(tau)/sigma*(L(tau)) должна менять знак на [lo, hi]."""
    def g(lt):
        t = math.exp(lt)
        return math.log(law.sigma(t)) - math.log(sigstar_fn(lc_of_tau(t)))
    glo, ghi = g(math.log(lo)), g(math.log(hi))
    if glo > 0 or ghi < 0:
        raise ValueError("корень уравнения интервала вне [lo, hi]")
    tau = math.exp(brentq(g, math.log(lo), math.log(hi), xtol=1e-12, rtol=1e-12, maxiter=200))
    return tau, (not law.in_range(tau))


def interval_etsi(sig_star, v_K_per_min=0.5):
    """Предельный переход: sigma = v*tau/2  ->  tau* = 2 sigma*/v (с)."""
    return 2.0 * sig_star / (v_K_per_min / 60.0)


# --------------------------------------------------------------------------- какой член модели доминирует
def dG_thermal_only(E, dT_scale, alpha, f_hz=F_HZ):
    """Формулы (1), (2), (8), (10) БЕЗ фазового шума источника (sigma_ij^2 из формулы (3) положено равным 0).
    Реализует ту же свёртку, что Ensemble.dG_samples, но без множителя exp(-sigma_ij^2/2). Возвращает dG по реализациям."""
    N = E.N
    dtau = alpha * E.L * (E.z * dT_scale / 2.0) * 1e-12
    dphi = 2 * np.pi * f_hz * dtau
    dphi = np.mod(dphi + np.pi, 2 * np.pi) - np.pi
    eta = np.cos(dphi[:, :, None] - dphi[:, None, :])
    idx = np.arange(N)
    eta[:, idx, idx] = 1.0
    eta_c = np.maximum(eta.sum(axis=(1, 2)) / N ** 2, 1.0 / N)
    return -10.0 * np.log10(eta_c)


def noise_term_at_threshold(E, sig_star_K, alpha, f_hz=F_HZ, osc="photonic", n_sub=2000):
    """Вклад фазового шума источника (формула (3)) в точке sigma_T = sigma*, где тепловая потеря равна порогу.
    sigma_ij^2 считается от тепловых разностей задержек dtau_ij (как в Ensemble.dG_samples), по первым n_sub реализациям.
    Возвращает: максимум и среднее sigma_ij^2 (рад^2), верхнюю оценку добавки к потере одной пары 4,343*sigma^2/2 (дБ),
    разность полной и «только тепловой» средней потери (на уровне округления float64) и максимум свёрнутой разности фаз."""
    from phase_noise_model import phase_diff_variance
    dT = 2.0 * sig_star_K
    dtau = alpha * E.L * (E.z * dT / 2.0) * 1e-12
    iu, ju = E.iu, E.ju
    dtp = np.abs(dtau[:n_sub][:, iu] - dtau[:n_sub][:, ju])
    s2 = phase_diff_variance(dtp.ravel(), f_hz, osc).reshape(dtp.shape)
    full = float(np.mean(E.dG_samples(dT, alpha=alpha, f_hz=f_hz, osc=osc)))
    th = float(np.mean(dG_thermal_only(E, dT, alpha, f_hz)))
    dphi = 2 * np.pi * f_hz * dtau
    dphi_pair = np.abs(dphi[:, :, None] - dphi[:, None, :])
    return dict(dG_full=full, dG_thermal_only=th, diff_full_minus_thermal_db=full - th,
                sigma2_noise_max=float(s2.max()), sigma2_noise_mean=float(s2.mean()),
                pair_loss_noise_upper_db=float(10.0 / math.log(10.0) * s2.max() / 2.0),
                rms_pair_phase_rad=float(np.sqrt(np.mean(dphi_pair ** 2))),
                max_pair_phase_rad=float(dphi_pair.max()))
