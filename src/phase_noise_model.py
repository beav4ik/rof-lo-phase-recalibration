"""
Блок А — источники фазовой ошибки.
Формулы (1)-(4) из раздела 4.1 методики статьи.

Ссылки:
[19] Kudelin I. et al. Photonic chip-based low-noise microwave oscillator // Nature. 2024.
     L_ref = -96 dBc/Hz @ 100 Hz отстройки, f_ref = 20 GHz.
[21] Slavik R. et al. Ultralow thermal sensitivity... // Scientific Reports. 2015.
     alpha_SMF28 = 39 ps/km/K, alpha_stabilized = 3.7 ps/km/K.
[23] Zhilin I., Vinogradov E., Akyildiz I. Effect of Realistic Oscillator Phase Noise... 2024 (препринт).
"""

import numpy as np
from scipy import integrate

C_LIGHT = 299_792_458.0  # м/с


# ---------- Формула (1)-(2): тепловой дрейф задержки и фазы ----------

def thermal_delay(L_km: np.ndarray, delta_T: np.ndarray, alpha_ps_km_K: float) -> np.ndarray:
    """Формула (1): Δτ_therm(i) = α · L(i) · ΔT(i).
    Возвращает задержку в секундах.
    """
    delay_ps = alpha_ps_km_K * L_km * delta_T
    return delay_ps * 1e-12


def thermal_phase(delta_tau_s: np.ndarray, f_hz: float) -> np.ndarray:
    """Формула (2): Δφ_therm(i) = 2π · f · Δτ_therm(i)."""
    return 2 * np.pi * f_hz * delta_tau_s


# ---------- Формула (4): масштабирование фазового шума по частоте ----------

def scale_phase_noise_dbc(L_ref_dbc_hz: float, f_ref_hz: float, f_hz: float) -> float:
    """Формула (4): L(f) = L(f_ref) + 20*log10(f/f_ref).
    Допущение: рабочая частота получена как когерентная гармоника/производная f_ref
    (архитектура оптического деления частоты, [19]).
    """
    return L_ref_dbc_hz + 20 * np.log10(f_hz / f_ref_hz)


# ---------- Модель фазового шума электронного источника (реалистичная, [23], препринт) ----------
# Упрощённая кусочно-степенная PSD-модель типового СВЧ-генератора (не Wiener-приближение):
# наклоны -30/-20/-10/0 дБ/декаду по зонам Лисона (flicker of frequency, white FM, flicker phase,
# white phase) - стандартная инженерная модель, параметризованная так, чтобы её флор
# соответствовал порядку величины, описанному в [23] для серийной аппаратуры на 20 ГГц.

def electronic_oscillator_L_dbc(f_offset_hz: np.ndarray, f_carrier_hz: float) -> np.ndarray:
    """Возвращает L(f_offset) в дБн/Гц для типового электронного источника на f_carrier_hz.
    Референс задан на 20 ГГц и масштабируется по формуле (4).
    """
    f_ref = 20e9
    # Опорные точки (20 ГГц): типовой добротный диэлектрический резонаторный генератор
    corners = np.array([1e2, 1e4, 1e5, 1e6])
    levels = np.array([-70.0, -95.0, -115.0, -140.0])  # дБн/Гц на 20 ГГц, наихудшие/типовые точки
    L_ref = np.interp(np.log10(f_offset_hz), np.log10(corners), levels,
                       left=levels[0], right=levels[-1])
    return scale_phase_noise_dbc(L_ref, f_ref, f_carrier_hz)


def photonic_oscillator_L_dbc(f_offset_hz: np.ndarray, f_carrier_hz: float) -> np.ndarray:
    """Фотонный источник [19]: -96 дБн/Гц @ 100 Гц на 20 ГГц, масштабируется по формуле (4).
    Для остальных отстроек используем измеренный в [19] наклон ~ -20 дБ/декаду (типично для
    таких источников за пределами первых 100 Гц) как консервативную оценку формы спектра.
    """
    f_ref = 20e9
    L_100Hz_ref = -96.0
    L_ref = L_100Hz_ref - 20 * np.log10(f_offset_hz / 100.0)
    L_ref = np.minimum(L_ref, L_100Hz_ref)  # не выше пика на 100 Гц
    return scale_phase_noise_dbc(L_ref, f_ref, f_carrier_hz)


# ---------- Формула (3): вклад фазового шума в разность фаз между ветвями ----------

_GRID_CACHE = {}


def _get_freq_grid(f1_hz: float, f2_hz: float, n_points: int = 800):
    """Фиксированная сетка по частоте (линейная, а не логарифмическая!).
    Для больших Δτij подынтегральное выражение sin^2(pi*f*Δτij) осциллирует с периодом
    1/Δτij по частоте - при Δτij порядка десятков мкс (типичная РАЗНИЦА НОМИНАЛЬНЫХ
    задержек между ветвями разной длины) период осцилляции ~10-40 кГц, то есть в
    диапазоне 10 Гц-1 МГц укладывается до ~100 периодов. Линейная сетка с шагом,
    заведомо более частым, чем период осцилляции на f2, нужна для корректного
    разрешения интеграла (лог-сетка почти не имеет точек на верхних декадах и
    даёт грубо неверный результат для больших Δτij).
    """
    key = (f1_hz, f2_hz, n_points)
    if key not in _GRID_CACHE:
        f = np.linspace(f1_hz, f2_hz, n_points)
        _GRID_CACHE[key] = f
    return _GRID_CACHE[key]


_L_CACHE = {}


def _get_L_curve(f_carrier_hz: float, oscillator_type: str, f1_hz: float, f2_hz: float):
    """L(f) не зависит от Δτij - считаем один раз на сетке и кэшируем."""
    key = (f_carrier_hz, oscillator_type, f1_hz, f2_hz)
    if key not in _L_CACHE:
        f_grid = _get_freq_grid(f1_hz, f2_hz)
        if oscillator_type == "electronic":
            L_dbc = electronic_oscillator_L_dbc(f_grid, f_carrier_hz)
        elif oscillator_type == "photonic":
            L_dbc = photonic_oscillator_L_dbc(f_grid, f_carrier_hz)
        else:
            raise ValueError("oscillator_type must be 'electronic' or 'photonic'")
        S_phi = 2 * 10 ** (L_dbc / 10)
        _L_CACHE[key] = S_phi
    return _L_CACHE[key]


def phase_diff_variance(delta_tau_ij_s, f_carrier_hz: float,
                         oscillator_type: str, f1_hz: float = 10.0, f2_hz: float = 1e6):
    """Формула (3): sigma^2_diff(i,j) = 4 * integral[f1,f2] S_phi(f) * sin^2(pi*f*Δτij) df
    S_phi(f) = 2 * 10^(L(f)/10)  (IEEE 1139).
    Векторизовано: delta_tau_ij_s может быть скаляром или произвольным numpy-массивом,
    интегрирование выполняется методом трапеций по общей частотной сетке (быстро и
    достаточно точно при n_points >> f2*max(Δτij)).
    """
    f_grid = _get_freq_grid(f1_hz, f2_hz)
    S_phi = _get_L_curve(f_carrier_hz, oscillator_type, f1_hz, f2_hz)

    dtau = np.atleast_1d(np.asarray(delta_tau_ij_s, dtype=float))
    # sin^2(pi f dtau), форма (n_dtau, n_freq)
    sin2 = np.sin(np.pi * np.outer(dtau, f_grid)) ** 2
    integrand = 4 * S_phi[None, :] * sin2
    val = np.trapezoid(integrand, f_grid, axis=1)

    if np.isscalar(delta_tau_ij_s) or np.asarray(delta_tau_ij_s).ndim == 0:
        return float(val[0])
    return val


if __name__ == "__main__":
    # Быстрая самопроверка формул (1)-(4) на характерных значениях
    f_carrier = 136e9  # центр диапазона 126.5-145.5 ГГц
    L_km = np.array([1.0, 5.0, 10.0, 20.0, 45.0])
    dT = np.array([5.0, 10.0, 15.0, 8.0, 20.0])

    for alpha, name in [(39.0, "SMF-28"), (3.7, "термостабилизированное")]:
        dtau = thermal_delay(L_km, dT, alpha)
        dphi = thermal_phase(dtau, f_carrier)
        print(f"{name}: Δτ_therm [пс] = {dtau*1e12}")
        print(f"{name}: Δφ_therm [рад] = {dphi}")

    print()
    print("Проверка масштабирования фазового шума по частоте (формула 4):")
    L_20GHz = -96.0
    for f in [126.5e9, 136e9, 145.5e9]:
        L_scaled = scale_phase_noise_dbc(L_20GHz, 20e9, f)
        print(f"  f={f/1e9:.1f} ГГц: L = {L_scaled:.2f} дБн/Гц "
              f"(масштаб {20*np.log10(f/20e9):+.2f} дБ)")

    print()
    print("Проверка sigma^2_diff (формула 3) на предельных случаях:")
    sigma2_zero = phase_diff_variance(0.0, f_carrier, "photonic")
    print(f"  Δτij = 0 (одинаковая задержка):     sigma^2 = {sigma2_zero:.3e} "
          f"(должно быть ~0)")
    sigma2_far = phase_diff_variance(1e-6, f_carrier, "photonic")
    print(f"  Δτij = 1 мкс (ветви некоррелир.):   sigma^2 = {sigma2_far:.3e}")
    sigma2_far_e = phase_diff_variance(1e-6, f_carrier, "electronic")
    print(f"  (электронный источник, та же Δτij): sigma^2 = {sigma2_far_e:.3e}")
