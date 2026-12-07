# rof-lo-phase-recalibration

Code and data for the manuscript submitted to Zhurnal Radioelektroniki (2026):
"Phase Recalibration Interval in Radio-Photonic Distributed Antenna Systems for 6G"
(Russian title: «Интервал перекалибровки фазы в радиофотонных распределённых антенных системах 6G»).

The code computes the admissible interval between phase recalibrations of a distributed antenna
system (126.5-145.5 GHz) whose local oscillator is distributed over optical fibre, under thermal
delay drift of the fibre. The model covers a point and an integral (path-averaged) description of
the temperature field, Monte Carlo over node layouts, quadrature, Sobol indices, and interval
estimates for measured temperature regimes (air cable, buried cable).

## Reproduction

Python 3.12; `pip install -r requirements.txt`. Network access is needed only for `fetch_data.py`.

```
python reproduce.py --quick        # about 2 min, reduced samples, point-model results
python reproduce.py                # full run of the point-model scripts, about 15 min on 8 cores
```

Scripts of the integral model are run separately from the repository root. Intermediate arrays are
written to `cache/`, results to `results_check/` (override with `ZHRE_OUT`, `ZHRE_CACHE`); the
reference results used in the manuscript are in `results/`. Random seeds are fixed.

```
python scripts/check_integral_core.py          # seconds, self-check of the integral core
python scripts/build_k_cache.py cluster        # covariance cache for the cluster ensemble
python scripts/build_k_cache.py onetier        # same for the single-tier scheme (about 6 min)
python scripts/conf_percentiles.py             # Table 2
python scripts/regimes_integral.py             # Table 4, prints the comparison with reference values
python scripts/fig_beta_integral.py            # Fig. 2 (--quick for a reduced run)
python scripts/fig_modes_integral.py           # Fig. 3
```

Order constraints: `conf_percentiles.py`, `outage_probability.py`, `architectures.py`,
`delta_sensitivity.py`, `percentile_origin.py` need the cache from `build_k_cache.py`;
`corr_length_lag.py` needs `corr_length_sensitivity.json`; `table4_scaling.py` needs
`conf_percentiles.json` and `architectures.json`; `regimes_integral.py` needs `table4_scaling.json`.
If a prerequisite is missing in `results_check/`, the reference file from `results/` is used.
Scripts that save results block by block skip finished blocks on a rerun.

## Scripts and manuscript items

The assignment of the supplementary sections is made by content and should be checked against the final text.

| Script | Result file(s) | Manuscript item |
|---|---|---|
| `conf_percentiles.py` (+ `build_k_cache.py`) | `conf_percentiles.json` | Table 2 |
| `trunk_independent_drift.py` | `trunk_independent_drift.json`, `beta_point_table.csv`, `beta_integral_table.csv` | Table 3, check of formula (13), Sect. S8 |
| `fig_beta_integral.py` | `fig_beta_integral.json`, `figures/fig_beta_integral.*` | Fig. 2 |
| `regimes_integral.py` (+ `table4_scaling.py`) | `regimes_integral.json`, `table4_scaling.json` | Table 4 |
| `fig_modes_integral.py` | `figures/fig_modes_integral.*` | Fig. 3 |
| `make_figures.py` | `figures/fig_scheme.png` | Fig. 1 |
| `fetch_data.py`, `src/temperature_stats.py`, `src/sigma_units.py` | `data/derived/*.csv` | Table S1, temperature laws |
| `outage_probability.py` | `outage_cluster.json`, `outage_onetier.json` | Sect. S2, Table S2 |
| `architectures.py` | `architectures.json` | Sect. S3, Tables S3-S4 |
| `delta_sensitivity.py` | `delta_sensitivity.json`, `.csv` | Sect. S4, Tables S5-S6 |
| `corr_length_sensitivity.py`, `corr_length_lag.py` | `corr_length_sensitivity.json`, `corr_length_lag.json` | Sect. S5, Tables S7-S8 |
| `elasticities.py`, `sobol.py` | `elasticities.json`, `sobol_power_m*_n500.json` | Sect. S6, Tables S9-S10 |
| `deterministic_heating.py` | `deterministic_heating.json` | Sect. S7 (S9) |
| `check_kij.py`, `integral_onetier.py`, `integral_cluster.py`, `criteria_check.py`, `beta_asymptotics.py` | `kij_check.json`, `integral_onetier.json`, `integral_cluster.json`, `criteria_check.json`, `beta_asymptotics.json` | Sect. S8-S9 (checks of quadrature and field model) |
| `percentile_origin.py` | `percentile_origin.json` | Sect. S9 |
| `noise_loss.py`, `phase_noise.py`, `dispersion_misc.py` | `noise_loss.json`, `phase_noise.json`, `dispersion_misc.json` | Sect. S11 |
| `gamma_margins.py`, `trunk.py`, `regimes_point.py`, `cluster_grid_point.py` | `gamma_margins.json`, `trunk.json`, `regimes_point.json`, `cluster_grid_point.json` | point-model results (earlier revision of the calculation) |

Supplementary materials: `supplementary/supplementary_materials_ru.md`.

`reproduce.py` recomputes the point-model scripts and compares 87 numbers with `article_numbers.json`.
The registry corresponds to the point-model version of the text; the numbers of the current version
come from the integral-model scripts above and are stored in `results/`.

## Layout

```
src/            model modules (core, quad, cluster, core_integral, fast_mc, sensitivity_*, laws, ...)
scripts/        calculation scripts
results/        reference results (json, csv)
figures/        manuscript figures
data/derived/   derived temperature tables (D_T_tau, sigma_units, spatial_difference)
supplementary/  supplementary materials (Russian)
```

## Data

Raw temperature series are not included (about 180 MB); `fetch_data.py` downloads them into
`data/raw/`. Derived tables in `data/derived/` are aggregates over station-months and seasons.

| Source | Terms |
|---|---|
| Meteostat bulk hourly data, Moscow (WMO 27612) | CC BY 4.0, attribution to Meteostat and primary providers |
| NOAA GML SURFRAD, Bondville IL and Penn State PA | US government data, attribution requested: "Data provided by NOAA Global Monitoring Laboratory" |
| Finnish Meteorological Institute open data, Helsinki stations | CC BY 4.0 |

To rebuild the derived tables from raw series:

```
python fetch_data.py --sets meteostat surfrad fmi
python src/temperature_stats.py --only all
python src/sigma_units.py
```

## License

Code: MIT (`LICENSE`). Data: terms of the providers listed above.

---

## Кратко по-русски

Репозиторий содержит код и производные данные к статье «Интервал перекалибровки фазы в радиофотонных
распределённых антенных системах 6G» (рукопись направлена в «Журнал радиоэлектроники», 2026).
Рассчитывается допустимый интервал между перекалибровками фазы узлов распределённой антенной системы
126,5–145,5 ГГц при раздаче гетеродина по оптоволокну и температурном дрейфе задержки: точечная и
интегральная модели поля, Монте-Карло по раскладкам узлов, квадратура, индексы Соболя, оценки по
реальным температурным режимам (воздушный и подземный кабель).

Воспроизведение:

```
pip install -r requirements.txt
python reproduce.py --quick                    # около 2 минут, точечная модель
python scripts/check_integral_core.py          # самопроверка ядра интегральной модели
python scripts/build_k_cache.py cluster        # кэш ковариаций (кластер)
python scripts/conf_percentiles.py             # табл. 2
python scripts/regimes_integral.py             # табл. 4 и сверка с контрольными значениями
python scripts/fig_beta_integral.py            # рис. 2
python scripts/fig_modes_integral.py           # рис. 3
```

Соответствие скриптов таблицам и рисункам статьи и доп. материалов (разделы S1–S11, табл. S1–S10) дано
в таблице выше. Промежуточные массивы пишутся в `cache/`, результаты пересчёта – в `results_check/`;
эталонные результаты лежат в `results/`. Зёрна генераторов фиксированы, готовые блоки при повторном
запуске пропускаются. Соответствие разделов S скриптам установлено по содержанию и требует сверки с
окончательным текстом.

Данные: сырые ряды Meteostat (Москва, ВДНХ), NOAA SURFRAD (Бондвилл, Пенн-Стейт) и Метеорологического
института Финляндии не включены, загружаются `fetch_data.py`; в `data/derived/` лежат производные
таблицы. Лицензия кода – MIT, данных – условия поставщиков.
