"""
Блок Б — геометрическая и статистическая модель решётки.
Формулы (5)-(7) из раздела 4.2 методики статьи.
"""

import numpy as np


def generate_positions(N: int, R_km: float, rng: np.random.Generator) -> np.ndarray:
    """Равномерное случайное размещение N точек доступа в круге радиусом R_km.
    Возвращает массив (N, 2) координат в км.
    """
    r = R_km * np.sqrt(rng.uniform(0, 1, size=N))
    theta = rng.uniform(0, 2 * np.pi, size=N)
    x = r * np.cos(theta)
    y = r * np.sin(theta)
    return np.column_stack([x, y])


def fiber_lengths(positions_km: np.ndarray, k_route: float = 1.4) -> np.ndarray:
    """Формула (5): L(i) = k_route * r(i), r(i) - расстояние от BBU (0,0)."""
    r = np.linalg.norm(positions_km, axis=1)
    return k_route * r


def pairwise_distance_matrix(positions_km: np.ndarray) -> np.ndarray:
    diff = positions_km[:, None, :] - positions_km[None, :, :]
    return np.linalg.norm(diff, axis=2)


def correlated_temperature_field(positions_km: np.ndarray, L_corr_km: float,
                                  dT_scale: float, rng: np.random.Generator) -> np.ndarray:
    """Формула (6): C(r) = exp(-r / L_corr). Генерирует ΔT(i) как гауссовский
    случайный процесс с этой корреляционной функцией, отмасштабированный на dT_scale
    (используется как половина полного размаха: значения примерно в [-dT_scale, +dT_scale],
    т.к. это ОТКЛОНЕНИЕ от температуры калибровки, а не абсолютная температура).
    """
    N = positions_km.shape[0]
    dist = pairwise_distance_matrix(positions_km)

    if L_corr_km <= 0:
        cov = np.eye(N)
    else:
        cov = np.exp(-dist / L_corr_km)

    # регуляризация для устойчивости разложения при вырожденных случаях
    cov = cov + 1e-9 * np.eye(N)
    L_chol = np.linalg.cholesky(cov)
    z = rng.standard_normal(N)
    field = L_chol @ z  # единичная дисперсия, корреляция как задано

    # масштабируем так, чтобы typичное (1-сигма) отклонение соответствовало dT_scale/2
    # (dT_scale трактуем как полный типичный размах, т.е. ±dT_scale/2 на уровне ~1 сигма)
    return field * (dT_scale / 2.0)


def sanity_check_limits():
    """Проверка вырожденных случаев L_corr -> 0 и L_corr -> inf, обещанная в статье."""
    rng = np.random.default_rng(42)
    positions = generate_positions(N=8, R_km=5.0, rng=rng)

    # L_corr -> 0: температуры должны быть практически независимы (низкая корреляция между соседями)
    field_indep = np.array([correlated_temperature_field(positions, 1e-6, 20.0, rng)
                             for _ in range(2000)])
    corr_indep = np.corrcoef(field_indep[:, 0], field_indep[:, 1])[0, 1]
    print(f"L_corr -> 0:   корреляция между соседними элементами ~ {corr_indep:.3f} "
          f"(ожидаем ~0)")

    # L_corr -> inf: все элементы должны получать практически одинаковое значение
    field_dep = np.array([correlated_temperature_field(positions, 1e6, 20.0, rng)
                           for _ in range(2000)])
    corr_dep = np.corrcoef(field_dep[:, 0], field_dep[:, 1])[0, 1]
    print(f"L_corr -> inf: корреляция между соседними элементами ~ {corr_dep:.3f} "
          f"(ожидаем ~1)")


if __name__ == "__main__":
    rng = np.random.default_rng(0)

    positions = generate_positions(N=8, R_km=5.0, rng=rng)
    L = fiber_lengths(positions)
    print("Расстояния от BBU (км):", np.round(np.linalg.norm(positions, axis=1), 2))
    print("Длины волокна L(i) (км), k_route=1.4:", np.round(L, 2))

    dT = correlated_temperature_field(positions, L_corr_km=0.5, dT_scale=20.0, rng=rng)
    print("Пример поля ΔT(i) (°C), L_corr=500 м:", np.round(dT, 2))

    print()
    sanity_check_limits()
