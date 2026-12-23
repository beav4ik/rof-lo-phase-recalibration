# -*- coding: utf-8 -*-
"""Загрузка исходных метеорядов в data/raw/ (в репозиторий они не входят: объём ~190 МБ, условия использования – см. README).

Наборы:
  meteostat  – Москва, ВДНХ (WMO 27612), почасовой ряд, один файл ~0,7 МБ;
  surfrad    – NOAA SURFRAD, Бондвилл (IL) и Пенн-Стейт (PA), суточные файлы за январь, апрель, июль, октябрь 2021 и 2022 (~164 МБ);
  fmi        – Метеорологический институт Финляндии, 8 станций Хельсинки, t2m, 10 мин, те же месяцы 2021 года (~10 МБ);
  asos       – NOAA ASOS 1 мин (DSI 6406), станция KCMI (Шампейн, IL), те же месяцы 2021 года (~17 МБ), пара к станции Бондвилл.
Запуск:  python fetch_data.py --sets meteostat surfrad fmi asos   (--dry-run – только показать адреса)
Файлы, уже лежащие на диске, не перекачиваются. Ключей и регистрации не требуется.
"""
import argparse
import calendar
import datetime as dt
import sys
import time
import urllib.request
from pathlib import Path

RAW = Path(__file__).resolve().parent / "data" / "raw"
MONTHS = (1, 4, 7, 10)
SURFRAD = {"Bondville_IL": "bon", "Penn_State_PA": "psu"}
METEOSTAT_URL = "https://bulk.meteostat.net/v2/hourly/27612.csv.gz"
SURFRAD_URL = "https://gml.noaa.gov/aftp/data/radiation/surfrad/{site}/{year}/{pref}{yy:02d}{doy:03d}.dat"
FMI_URL = ("https://opendata.fmi.fi/wfs?service=WFS&version=2.0.0&request=getFeature"
           "&storedquery_id=fmi::observations::weather::multipointcoverage&bbox=24.6,60.05,25.3,60.4"
           "&parameters=t2m&timestep=10&starttime={a}&endtime={b}")

ASOS_URL = "https://www.ncei.noaa.gov/pub/data/asos-onemin/6406-{year}/64060KCMI{year}{m:02d}.dat"


def jobs(sets):
    out = []
    if "meteostat" in sets:
        out.append((METEOSTAT_URL, RAW / "raw_meteostat" / "27612_hourly.csv.gz"))
    if "surfrad" in sets:
        for site, pref in SURFRAD.items():
            for year in (2021, 2022):
                for m in MONTHS:
                    for d in range(1, calendar.monthrange(year, m)[1] + 1):
                        doy = dt.date(year, m, d).timetuple().tm_yday
                        out.append((SURFRAD_URL.format(site=site, year=year, pref=pref, yy=year % 100, doy=doy),
                                    RAW / "raw_surfrad" / site / f"{pref}{year % 100:02d}{doy:03d}.dat"))
    if "fmi" in sets:
        for m in MONTHS:
            last = calendar.monthrange(2021, m)[1]
            for d0 in (1, 8, 15, 22, 29):
                a = dt.datetime(2021, m, d0)
                b = min(a + dt.timedelta(days=7), dt.datetime(2021, m, last) + dt.timedelta(days=1)) - dt.timedelta(minutes=10)
                out.append((FMI_URL.format(a=a.strftime("%Y-%m-%dT%H:%M:%SZ"), b=b.strftime("%Y-%m-%dT%H:%M:%SZ")),
                            RAW / "raw_multistation" / "helsinki_fmi" / f"fmi_helsinki_t2m_{a:%Y%m%d}.xml"))
    if "asos" in sets:
        for m in MONTHS:
            out.append((ASOS_URL.format(year=2021, m=m), RAW / "raw_asos1min" / f"64060KCMI2021{m:02d}.dat"))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sets", nargs="+", choices=["meteostat", "surfrad", "fmi", "asos"], default=["meteostat", "surfrad", "fmi", "asos"])
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()
    todo = jobs(args.sets)
    print(len(todo), "файлов")
    for i, (url, dest) in enumerate(todo, 1):
        if dest.exists() and dest.stat().st_size > 0:
            continue
        if args.dry_run:
            print(url, "->", dest.relative_to(RAW.parent.parent))
            continue
        dest.parent.mkdir(parents=True, exist_ok=True)
        for attempt in range(3):
            try:
                req = urllib.request.Request(url, headers={"User-Agent": "python-urllib"})
                with urllib.request.urlopen(req, timeout=120) as r, open(dest, "wb") as fh:
                    fh.write(r.read())
                break
            except Exception as e:  # повтор при сетевой ошибке
                print("ошибка", url, e, file=sys.stderr)
                time.sleep(3 * (attempt + 1))
        else:
            print("НЕ СКАЧАНО:", url, file=sys.stderr)
        if i % 50 == 0:
            print(i, "/", len(todo))


if __name__ == "__main__":
    main()
