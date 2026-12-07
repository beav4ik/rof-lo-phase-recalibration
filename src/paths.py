# -*- coding: utf-8 -*-
"""Пути пакета (все относительно корня репозитория) и режим быстрого прогона.

ZHRE_OUT   – каталог результатов пересчёта (по умолчанию results_check/); эталонные результаты статьи лежат в results/.
ZHRE_QUICK – "1": уменьшенные выборки (в 10 раз меньше раскладок и реализаций), для проверки работоспособности.
"""
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DERIVED = ROOT / "data" / "derived"      # производные таблицы (в репозитории)
RAW = ROOT / "data" / "raw"              # сырые ряды (скачиваются fetch_data.py, в репозиторий не входят)
REFERENCE = ROOT / "results"             # результаты, давшие числа статьи
OUT = Path(os.environ.get("ZHRE_OUT", ROOT / "results_check"))
FIGURES = ROOT / "figures"
CACHE = Path(os.environ.get("ZHRE_CACHE", ROOT / "cache"))   # промежуточные массивы (K_ij, Q_ij), в репозиторий не входят
QUICK = os.environ.get("ZHRE_QUICK") == "1"
OUT.mkdir(parents=True, exist_ok=True)


def scale(n, quick_div=10, floor=1000):
    """число раскладок/реализаций: полное значение или уменьшенное в быстром режиме"""
    return n if not QUICK else max(int(n // quick_div), floor)


def find_result(name):
    """файл результата: из каталога пересчёта, если он там есть, иначе из эталонных результатов"""
    p = OUT / name
    return p if p.exists() else REFERENCE / name
