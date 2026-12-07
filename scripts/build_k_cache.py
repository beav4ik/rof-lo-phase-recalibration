# -*- coding: utf-8 -*-
"""Кэш ковариаций интегралов поля по трассам K_ij (км^2 при sigma_T = 1 К) для ансамблей конфигураций:
точечная модель и интегральная B (лучи из общей точки, k = 1,4, l = 500 м). Кэш пишется в cache/ (путь задаёт ZHRE_CACHE).
Запуск: python scripts/build_k_cache.py cluster | onetier   (кластер около 2 мин, одноярусная около 6 мин)
Ансамбли: кластер – R = 100 м, N = 8, 100000 конфигураций, зерно 101 (веса радиолинии a = 1/d 10^(-gamma d/20), как в gamma_margins.py);
одноярусная – R = 5 км, N = 8, 100000 конфигураций, зерно 11 (равные амплитуды)."""
import _bootstrap  # noqa: F401
import sys, os, time
import numpy as np
from core_integral import *
CACHE.mkdir(parents=True, exist_ok=True)
K_ROUTE = 1.4; ELL = 0.5; N0 = 8


def K_point(E, ell, k=K_ROUTE):
    L = k * E["r"]
    return L[:, :, None] * L[:, None, :] * np.exp(-E["dist"] / ell)


if __name__ == "__main__":
    which = sys.argv[1]
    t0 = time.time()
    if which == "cluster":
        R, n, seed = 0.1, 100000, 101
    else:
        R, n, seed = 5.0, 100000, 11
    E = cluster_ens_xy(N0, R, n, seed)
    Kp = K_point(E, ELL)
    Ki = kmat_integral(E, ELL, K_ROUTE, "B")
    np.savez(f"{CACHE}/{which}.npz", Kp=Kp, Ki=Ki, a=E["a"], r=E["r"], dist=E["dist"])
    print(which, "готово", time.time() - t0, "с; min собств. Ki", float(np.linalg.eigvalsh(Ki).min()))
