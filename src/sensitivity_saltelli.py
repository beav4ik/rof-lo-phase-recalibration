# -*- coding: utf-8 -*-
"""
Схема Саltelli на numpy (SALib в окружении нет).
Выборка: квази-случайная последовательность Соболя (scipy.stats.qmc, скремблирование, фиксированное зерно)
размерности 2D; A = первые D столбцов, B = последние D. Матрицы AB_i - это A с i-м столбцом из B.
Порядок вычислений: f(A), f(B), f(AB_0), ..., f(AB_{D-1}); всего N*(D+2) вызовов модели.
Оценки:
  первого порядка  S_i  = mean( f(B) * (f(AB_i) - f(A)) ) / Var          (Saltelli et al., 2010)
  полный           S_Ti = 0.5 * mean( (f(A) - f(AB_i))^2 ) / Var          (Jansen, 1999)
Var - дисперсия по объединённой выборке f(A), f(B).
Доверительные интервалы - бутстреп по строкам (строка = одна тройка A_k, B_k, AB_i,k), 95 %.
"""
import numpy as np
from scipy.stats import qmc


def saltelli_points(m, D, seed=12345):
    """Единичные точки (N*(D+2), D), N = 2**m. Порядок: A, B, AB_0..AB_{D-1}."""
    X = qmc.Sobol(d=2 * D, scramble=True, seed=seed).random_base2(m)
    A, B = X[:, :D], X[:, D:]
    blocks = [A, B]
    for i in range(D):
        AB = A.copy()
        AB[:, i] = B[:, i]
        blocks.append(AB)
    return np.vstack(blocks)


def _indices(fA, fB, fAB):
    var = np.var(np.concatenate([fA, fB]))
    S1 = np.mean(fB[:, None] * (fAB - fA[:, None]), axis=0) / var
    ST = 0.5 * np.mean((fA[:, None] - fAB) ** 2, axis=0) / var
    return S1, ST, var


def saltelli_indices(f, m, D, n_boot=2000, seed=777, conf=0.95):
    """f - вектор значений модели в порядке saltelli_points. Возвращает словарь с S1, ST и их ДИ."""
    N = 2 ** m
    f = np.asarray(f, dtype=float)
    assert f.size == N * (D + 2)
    fA, fB = f[:N], f[N:2 * N]
    fAB = np.column_stack([f[(2 + i) * N:(3 + i) * N] for i in range(D)])
    S1, ST, var = _indices(fA, fB, fAB)
    rng = np.random.default_rng(seed)
    b1, bt = np.empty((n_boot, D)), np.empty((n_boot, D))
    for b in range(n_boot):
        idx = rng.integers(0, N, N)
        b1[b], bt[b], _ = _indices(fA[idx], fB[idx], fAB[idx])
    lo, hi = (1 - conf) / 2 * 100, (1 + conf) / 2 * 100
    return dict(S1=S1, ST=ST, var=float(var), N=N, D=D,
                S1_lo=np.percentile(b1, lo, axis=0), S1_hi=np.percentile(b1, hi, axis=0),
                ST_lo=np.percentile(bt, lo, axis=0), ST_hi=np.percentile(bt, hi, axis=0),
                S1_half=1.96 * b1.std(axis=0), ST_half=1.96 * bt.std(axis=0))
