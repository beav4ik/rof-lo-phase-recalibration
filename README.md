# rof-lo-phase-recalibration

Code and data for the manuscript prepared for Zhurnal Radioelektroniki (Journal of Radio Electronics), 2026:
"Estimation of the Admissible Phase Recalibration Interval of Radio-Photonic Distributed Antenna Systems
Taking into Account the Temperature Drift of Delays"
(Russian title: «Оценка допустимого интервала фазовой перекалибровки радиофотонных распределенных антенных
систем с учетом температурного дрейфа задержек»).

The code computes the admissible interval between phase recalibrations of a distributed antenna
system (126.5-145.5 GHz) whose local oscillator is distributed over optical fibre, under thermal
delay drift of the fibre. The model covers a point and an integral (path-averaged) description of
the temperature field, Monte Carlo over node layouts, quadrature, Sobol indices, and interval
estimates for measured temperature series (aerial cable, buried cable).

## Reproduction

Python 3.12; `pip install -r requirements.txt`. Network access is needed only for `fetch_data.py`.
Results are written to `results_check/`, intermediate arrays to `cache/` (override with `ZHRE_OUT`,
`ZHRE_CACHE`). The reference results used in the manuscript are in `results/`. Random seeds are fixed.

```
python scripts/check_integral_core.py          # seconds, self-check of the integral core
python scripts/build_k_cache.py cluster        # covariance cache for the cluster ensemble
python scripts/build_k_cache.py onetier        # same for the single-tier scheme (about 6 min)
python scripts/conf_percentiles.py             # Table 2
python scripts/fig_beta_integral.py            # Fig. 2 (--quick for a reduced run)
python scripts/trunk_independent_drift.py      # Table 3
python scripts/percentile_sensitivity.py       # Sect. 4.2, sensitivity of the 95th-percentile interval
python scripts/additional_checks.py thresholds # one part per run, see the list below
python scripts/revision_checks.py correlation  # Sect. 4.2, one or several parts per run, see the list below
python scripts/mean_increment.py               # Sect. 4.4, non-zero mean temperature increment
python fetch_data.py                           # raw temperature series, about 190 MB
python scripts/regimes_integral.py             # Table 4, aerial cable and test rate
python scripts/regimes_direct.py               # Table 4, buried cable; needs the raw series
python scripts/fig_modes_direct.py             # Fig. 3
```

Parts of `additional_checks.py`: `thresholds`, `layout`, `limit`, `small_ell`, `large_ell`, `ensemble`,
`calibration`, `covariance`. The number of processes is set by the variable `PROCS` (default 2).

Parts of `revision_checks.py`: `correlation`, `geometry`, `direct`, `pmd`, `air`, `simple`, `series`, `point`, `scaling`, `measured`. The parts `measured`, `simple`,
`air` and `series` need the raw series.

Order constraints: `conf_percentiles.py`, `outage_probability.py`, `architectures.py`,
`delta_sensitivity.py`, `percentile_origin.py` need the cache from `build_k_cache.py`;
`corr_length_lag.py` needs `corr_length_sensitivity.json`; `table4_scaling.py` needs
`conf_percentiles.json` and `architectures.json`; `regimes_integral.py` needs `table4_scaling.json`;
`fig_modes_direct.py` needs `regimes_direct.json` and `regimes_integral.json`.
If a prerequisite is missing in `results_check/`, the reference file from `results/` is used.
Scripts that save results block by block skip finished blocks on a rerun.

## Scripts and manuscript items

| Manuscript item | Script | Result file(s) |
|---|---|---|
| Sect. 3.2, correlation radius from station pairs | `src/temperature_stats.py --only spatial`, `corr_length_lag.py` | `data/derived/spatial_difference.csv`, `corr_length_lag.json` |
| Sect. 3.4, checks of the calculation | `check_integral_core.py`, `integral_onetier.py`, `trunk_independent_drift.py`, `additional_checks.py covariance`, `additional_checks.py ensemble` | `integral_onetier.json`, `trunk_independent_drift.json`, `additional_checks_covariance.json`, `additional_checks_ensemble.json` |
| Table 2 | `conf_percentiles.py`, `delta_sensitivity.py` (separate trunk fibres) | `conf_percentiles.json`, `delta_sensitivity.json` |
| Fig. 2 | `fig_beta_integral.py` | `fig_beta_integral.json`, `figures/fig_beta_integral.*` |
| Sect. 4.1, loss thresholds | `additional_checks.py thresholds` | `additional_checks_thresholds.json` |
| Sect. 4.1, instantaneous loss | `outage_probability.py` | `outage_cluster.json` |
| Sect. 4.1, uniform heating | `deterministic_heating.py` | `deterministic_heating.json` |
| Sect. 4.2, cluster radius, routing factor, number of nodes, correlation radius | `percentile_sensitivity.py`, `additional_checks.py small_ell`, `large_ell`, `limit`, `layout` | `percentile_sensitivity.json`, `additional_checks_small_ell.json`, `additional_checks_large_ell.json`, `additional_checks_limit.json`, `additional_checks_layout.json` |
| Sect. 4.2, contribution of the correlation between branches, partly independent heating | `revision_checks.py correlation` | `revision_checks_correlation.json` |
| Sect. 4.2, shifted branching point, regular node layouts | `revision_checks.py geometry` | `revision_checks_geometry.json` |
| Table 3 | `trunk_independent_drift.py` | `beta_integral_table.csv`, `beta_point_table.csv` |
| Sect. 4.3, trunk | `delta_sensitivity.py`, `architectures.py` | `delta_sensitivity.json`, `architectures.json` |
| Sect. 4.2, causes of the point-model bias for the cluster | `revision_checks.py point` | `revision_checks_point.json` |
| Sect. 4.2 and 4.4, single-tier scheme with a radius of 2.5 km, cluster with a correlation radius below 100 m | `revision_checks.py scaling` | `revision_checks_scaling.json` |
| Sect. 4.3, separate direct routes, dependence on the correlation radius and distance | `revision_checks.py direct` | `revision_checks_direct.json` |
| Sect. 4.3, calibration error | `delta_sensitivity.py`, `additional_checks.py calibration` | `delta_sensitivity.json`, `additional_checks_calibration.json` |
| Table 4, test rate and aerial cable | `regimes_integral.py` (+ `table4_scaling.py`) | `regimes_integral.json` |
| Table 4, buried cable; Sect. 4.4 | `regimes_direct.py` | `regimes_direct.json` |
| Sect. 4.4 and 4.6, medians under other conditions (loss thresholds, instantaneous loss, doubled coefficient, partly independent heating, separate trunk fibres, worst hour) | `revision_checks.py series` | `revision_checks_series.json` |
| Sect. 4.4, non-zero mean increment | `mean_increment.py` | `mean_increment.json` |
| Fig. 3 | `fig_modes_direct.py` | `figures/fig_modes_direct.png` |
| Sect. 4.5, phase noise | `noise_loss.py`, `phase_noise.py` | `noise_loss.json`, `phase_noise.json` |
| Sect. 4.5, polarisation mode dispersion, laser wavelength | `dispersion_misc.py` | `dispersion_misc.json` |
| Sect. 4.4 and 4.5, comparison with the measurements on a buried and an aerial line | `revision_checks.py measured` | `revision_checks_measured.json` |
| Sect. 4.5, interval with polarisation mode dispersion | `revision_checks.py pmd` | `revision_checks_pmd.json` |
| Sect. 4.6, two clusters, 10 m of exposed fibre, combined conditions | `revision_checks.py simple` | `revision_checks_simple.json` |
| Sect. 4.6, refractive index of air on the radio paths | `revision_checks.py air` | `revision_checks_air.json` |

In `dispersion_misc.json` the loss is computed without the 1/N term, and the rms difference of branch lengths is taken
over all pairs including i = j (44 m). The manuscript applies formula (10) for N = 8 and the rms over pairs of
different nodes, kR/3 = 47 m, so its values differ slightly from the file. The vibration part of this file scales the
measured drift in proportion to the branch length. The manuscript scales it as the square root of the length, see
`revision_checks_measured.json`.

Fig. 1 is a drawing of the two schemes and contains no calculated data. `make_figures.py` draws its earlier version.

### Materials of the earlier revision

The following files are kept for reference and are not the source of the numbers of the current text:

- `regimes_integral.json` gives buried-cable intervals obtained with a linear extension of the temperature
  law beyond 24 h (medians 5.7 and 36.8 h for the cluster). The manuscript uses the direct calculation
  from `regimes_direct.json` (6.1 and 38.1 h).
- `fig_modes_integral.py` and `figures/fig_modes_integral.*` show the same earlier buried-cable intervals.
- `gamma_margins.py`, `trunk.py`, `regimes_point.py`, `cluster_grid_point.py` belong to the point-model
  version of the calculation. `reproduce.py` recomputes them (`--quick` takes about 2 min, the full run about
  15 min on 8 cores) and compares 87 numbers with `article_numbers.json`, which also corresponds to that version.
- Labels (S4)-(S10) in the comments of some scripts are formula numbers of the earlier text. The expressions
  themselves are implemented in these scripts.

## Layout

```
src/            model modules (core, quad, cluster, core_integral, fast_mc, sensitivity_*, laws, ...)
scripts/        calculation scripts
results/        reference results (json, csv)
figures/        manuscript figures
data/derived/   derived temperature tables (D_T_tau, sigma_units, spatial_difference)
```

## Data

Raw temperature series are not included (about 190 MB); `fetch_data.py` downloads them into
`data/raw/`. Derived tables in `data/derived/` are aggregates over station-months and seasons.

| Source | Set in `fetch_data.py` | Terms |
|---|---|---|
| Meteostat bulk hourly data, Moscow (WMO 27612) | `meteostat` | CC BY 4.0, attribution to Meteostat and primary providers |
| NOAA GML SURFRAD, Bondville IL and Penn State PA | `surfrad` | US government data, attribution requested: "Data provided by NOAA Global Monitoring Laboratory" |
| Finnish Meteorological Institute open data, eight stations in the Helsinki area | `fmi` | CC BY 4.0 |
| NOAA NCEI ASOS one-minute data (DSI 6406), station KCMI, Champaign IL | `asos` | US government data |

`spatial_difference.csv` also contains pairs of Moscow stations from the NOAA ISD archive. They are not used in
the manuscript and are not downloaded by `fetch_data.py`.

To rebuild the derived tables from raw series:

```
python fetch_data.py --sets meteostat surfrad fmi asos
python src/temperature_stats.py --only all
python src/sigma_units.py
```

## License

Code: MIT (`LICENSE`). Data: terms of the providers listed above.

---

## Кратко по-русски

Репозиторий содержит код и производные данные к статье «Оценка допустимого интервала фазовой перекалибровки
радиофотонных распределенных антенных систем с учетом температурного дрейфа задержек» (рукопись готовится для
«Журнала радиоэлектроники», 2026). Рассчитывается допустимый интервал между перекалибровками фазы узлов
распределенной антенной системы 126,5–145,5 ГГц при раздаче гетеродина по оптоволокну и температурном дрейфе
задержки: точечная и интегральная модели поля, Монте-Карло по раскладкам узлов, квадратура, индексы Соболя,
оценки по рядам температуры для воздушного и подземного кабелей.

Порядок запуска приведен в разделе Reproduction, соответствие скриптов таблицам, рисункам и пунктам статьи –
в таблице выше. Промежуточные массивы пишутся в `cache/`, результаты пересчета – в `results_check/`, эталонные
результаты лежат в `results/`. Зерна генераторов фиксированы, готовые блоки при повторном запуске пропускаются.

Интервалы для подземного кабеля в статье (6,1 и 38,1 ч) получены прямым расчетом по рядам температуры
(`regimes_direct.py`). Значения 5,7 и 36,8 ч в `regimes_integral.json` относятся к прежней редакции, как и
точечные расчеты `reproduce.py`.

Данные: сырые ряды Meteostat (Москва, ВДНХ), NOAA SURFRAD (Бондвилл, Пенн-Стейт), Метеорологического института
Финляндии и NOAA ASOS (станция KCMI) не включены и загружаются программой `fetch_data.py`. В `data/derived/`
лежат производные таблицы. Лицензия кода – MIT, данных – условия поставщиков.
