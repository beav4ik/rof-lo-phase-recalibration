# -*- coding: utf-8 -*-
"""
Ускоренная, математически эквивалентная реализация pipeline.monte_carlo + find_recalibration_interval.

Что изменено относительно исходного кода (метод НЕ изменён, изменена только организация вычислений):
 1. Геометрия и единичное температурное поле для n_trials реализаций генерируются ОДИН раз
    (в исходном коде они пересоздавались на каждом шаге бисекции с тем же seed, т.е. были теми же самыми
    числами; поток случайных чисел и порядок вызовов rng сохранены: positions -> theta -> standard_normal).
 2. Дальше все реализации обрабатываются одним векторным вызовом numpy.
 3. Интеграл формулы (3) считается точно (sin^2) для |pi*f2*dtau| >= 0.05 и разложением sin^2 x ~ x^2 - x^4/3
    при меньших аргументах (в задаче dtau ~ пс-нс, аргумент <= 3e-3; относительная погрешность < 1e-8).
"""
import numpy as np
from phase_noise_model import _get_freq_grid, _get_L_curve
from geometry import generate_positions, pairwise_distance_matrix

RATE_ETSI = 0.5 / 60.0
RATE_CALM = RATE_ETSI / 10.0


class Ensemble:
    def __init__(self, N, R_km, L_corr_km, n_trials, seed, k_route=1.4):
        rng = np.random.default_rng(seed)
        self.N, self.n = N, n_trials
        self.L = np.empty((n_trials, N))
        self.z = np.empty((n_trials, N))
        for k in range(n_trials):
            pos = generate_positions(N, R_km, rng)
            self.L[k] = k_route * np.linalg.norm(pos, axis=1)
            dist = pairwise_distance_matrix(pos)
            cov = np.eye(N) if L_corr_km <= 0 else np.exp(-dist / L_corr_km)
            cov = cov + 1e-9 * np.eye(N)
            self.z[k] = np.linalg.cholesky(cov) @ rng.standard_normal(N)
        self.iu, self.ju = np.triu_indices(N, k=1)

    def dG_samples(self, dT_scale, alpha, f_hz, osc, f1=10.0, f2=1e6):
        N = self.N
        dtau = alpha * self.L * (self.z * dT_scale / 2.0) * 1e-12            # формула (1), с
        dphi = 2 * np.pi * f_hz * dtau                                        # формула (2)
        dphi = np.mod(dphi + np.pi, 2 * np.pi) - np.pi
        dphi_diff = dphi[:, :, None] - dphi[:, None, :]
        dtp = dtau[:, self.iu] - dtau[:, self.ju]                             # (n, P)
        fg = _get_freq_grid(f1, f2)
        S = _get_L_curve(f_hz, osc, f1, f2)
        x = np.pi * f2 * np.abs(dtp).max()
        if x < 0.05:
            I2 = np.trapezoid(4 * S * fg ** 2, fg)
            I4 = np.trapezoid(4 * S * fg ** 4, fg)
            s2p = (np.pi ** 2) * I2 * dtp ** 2 - (np.pi ** 4) * I4 * dtp ** 4 / 3.0
        else:
            s2p = np.empty_like(dtp)
            for i in range(dtp.shape[0]):
                s2p[i] = np.trapezoid(4 * S[None, :] * np.sin(np.pi * np.outer(dtp[i], fg)) ** 2, fg, axis=1)
        sig2 = np.zeros((self.n, N, N))
        sig2[:, self.iu, self.ju] = s2p
        sig2[:, self.ju, self.iu] = s2p
        eta = np.exp(-sig2 / 2.0) * np.cos(dphi_diff)
        idx = np.arange(N)
        eta[:, idx, idx] = 1.0
        eta_c = np.maximum(eta.sum(axis=(1, 2)) / N ** 2, 1.0 / N)            # формула (8) + «пол» 1/N
        return -10.0 * np.log10(eta_c)                                        # формула (10)

    def mean_dG(self, t, rate, **kw):
        return float(np.mean(self.dG_samples(rate * t, **kw)))

    def interval(self, threshold_db, rate, t_max_s=3600.0, **kw):
        """Та же бисекция, что в recalibration_budget.find_recalibration_interval."""
        lo, hi = 0.0, t_max_s
        dhi = self.mean_dG(hi, rate, **kw); tries = 0
        while dhi < threshold_db and tries < 10:
            hi *= 3; dhi = self.mean_dG(hi, rate, **kw); tries += 1
        for _ in range(25):
            mid = 0.5 * (lo + hi)
            if self.mean_dG(mid, rate, **kw) < threshold_db: lo = mid
            else: hi = mid
        return 0.5 * (lo + hi)
