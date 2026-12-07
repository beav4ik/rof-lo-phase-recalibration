# -*- coding: utf-8 -*-
"""Пересчёт чисел статьи и сверка с опубликованными значениями (article_numbers.json).

  python reproduce.py            полный пересчёт, ~15 мин на 8 ядрах (результаты в results_check/)
  python reproduce.py --quick    выборки в 10 раз меньше, Соболь только 2^8 точек, ~2 мин; допуск шире
  python reproduce.py --skip-run только сверка уже лежащих в results_check/ результатов
  python reproduce.py --from-raw дополнительно пересчитать производные таблицы из сырых рядов (после fetch_data.py)

Каждое число статьи (87 токенов) строится из результатов расчёта теми же формулами, что при вёрстке, и сравнивается с текстом статьи.
Полный режим: совпадение строки до последней напечатанной цифры. Быстрый режим: допуск 10 % плюс половина единицы последней цифры.
Код возврата 0, если все проверенные числа сошлись.
"""
import argparse, json, os, re, subprocess, sys, time
from pathlib import Path

ROOT = Path(__file__).resolve().parent
SRC = ROOT / "src"
SCRIPTS = ROOT / "scripts"
STEPS = [  # скрипт, аргументы, что считает
    ("gamma_margins.py", [], "gamma_margins.json: τ*, γ_p, порог, α, R_k, сетка"),
    ("trunk.py", [], "trunk.json: магистраль, k"),
    ("regimes_point.py", [], "regimes_point.json: табл. 4"),
    ("criteria_check.py", [], "criteria_check.json: Монте-Карло против квадратуры"),
    ("beta_asymptotics.py", [], "beta_asymptotics.json, beta_table.csv: β(N,κ), предел ℓ→∞"),
    ("cluster_grid_point.py", [], "cluster_grid_point.json: N_eff, веса, разброс амплитуд"),
    ("phase_noise.py", [], "phase_noise.json: фазовый шум источника"),
    ("dispersion_misc.py", [], "dispersion_misc.json: дисперсия, вибрация, PMD"),
]


def run(cmd, env):
    t0 = time.time()
    r = subprocess.run([sys.executable] + cmd, env=env, cwd=ROOT, capture_output=True, text=True, encoding="utf-8", errors="replace")
    return r.returncode, time.time() - t0, (r.stdout + r.stderr)[-1500:]


def nums(s):
    """числа из строки статьи (десятичная запятая, степени 10⁻ⁿ)"""
    s = s.replace("−", "-").replace("–", "|").replace(" ", "").replace("\u202f", "")
    s = re.sub(r"·10(⁻?)([⁰¹²³⁴⁵⁶⁷⁸⁹]+)", lambda m: "e" + ("-" if m.group(1) else "") + m.group(2).translate(str.maketrans("⁰¹²³⁴⁵⁶⁷⁸⁹", "0123456789")), s)
    return [float(x.replace(",", ".")) for x in re.findall(r"\d+(?:,\d+)?(?:e-?\d+)?", s)]


def decimals(s):
    m = re.findall(r"\d+,(\d+)", s)
    return max((len(x) for x in m), default=0)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--skip-run", action="store_true")
    ap.add_argument("--from-raw", action="store_true")
    ap.add_argument("--workers", type=int, default=min(8, os.cpu_count() or 1))
    a = ap.parse_args()
    out = ROOT / "results_check"; out.mkdir(exist_ok=True)
    env = dict(os.environ, ZHRE_OUT=str(out), ZHRE_QUICK="1" if a.quick else "0", PYTHONIOENCODING="utf-8")
    log = []
    ok_all = True
    if not a.skip_run:
        from concurrent.futures import ThreadPoolExecutor
        par = [([f"scripts/{s}"] + ar, d) for s, ar, d in STEPS]      # независимые расчёты идут параллельно
        seq = []                                                  # индексы Соболя используют все ядра, идут после
        if a.quick:
            seq.append((["scripts/sobol.py", "8", "100", str(a.workers)], "Соболь 2^8, 100 реализаций (быстрый вариант)"))
        else:
            for m in (8, 11, 13):
                seq.append((["scripts/sobol.py", str(m), "500", str(a.workers)], f"Соболь 2^{m}, 500 реализаций"))
        def go(x):
            return x, run(x[0], env)
        with ThreadPoolExecutor(len(par)) as ex:
            res = list(ex.map(go, par))
        res += [go(x) for x in seq]
        for (cmd, d), (rc, dt, tail) in res:
            print(f"{'OK ' if rc == 0 else 'ERR'} {dt:6.0f} с  {cmd[0]} {' '.join(cmd[1:])}  – {d}", flush=True)
            if rc:
                print(tail); ok_all = False
        rc, dt, tail = run(["scripts/make_figures.py"], env)
        print(f"{'OK ' if rc == 0 else 'ERR'} {dt:6.0f} с  scripts/make_figures.py  – рисунки 1–3 (results_check/figures/)", flush=True)
        ok_all &= rc == 0
    # ---- сверка чисел
    sys.path[:0] = [str(SRC), str(SCRIPTS)]
    os.environ["ZHRE_OUT"] = str(out); os.environ["ZHRE_IN"] = str(out); os.environ["ZHRE_QUICK"] = "1" if a.quick else "0"
    import article_numbers as an
    ref = json.load(open(ROOT / "article_numbers.json", encoding="utf-8"))
    skipped, bad, rows = [], [], []
    for k, v in ref.items():
        if k not in an.TOK:
            skipped.append(k); continue
        art, new = v["value"], an.TOK[k]
        A, B = nums(art), nums(new)
        if "±" in art and a.quick:           # разброс самого разброса при малых выборках не сравниваем
            A, B = A[:-1], B[:-1]
        if a.quick:
            tol_ok = len(A) == len(B) and all(abs(x - y) <= 0.10 * abs(x) + 0.5 * 10 ** -decimals(art) + 1e-12 for x, y in zip(A, B))
        else:
            tol_ok = (art == new) or (len(A) == len(B) and all(abs(x - y) <= 1e-9 * max(abs(x), 1) for x, y in zip(A, B)))
        rows.append((k, art, new, tol_ok))
        if not tol_ok:
            bad.append(k)
    key = ["tau_cl", "tau95_cl", "g95_cl", "g95_sg", "tau_trunk", "beta_kcl", "beta_k10", "reg_air_smf", "reg_gnd_smf", "abs_air", "abs_ground",
           "etsi_cl", "reg_sg", "reg_ratio", "lim_tinf", "thr_cl", "neff", "extr_pw", "extr_95"]
    lines = ["| токен | в статье | пересчёт | сошлось |", "|---|---|---|---|"]
    for k, art, new, ok in rows:
        if k in key or not ok:
            lines.append(f"| {k} | {art} | {new} | {'да' if ok else 'НЕТ'} |")
    # ---- разброс Монте-Карло по зёрнам (базовые случаи) и сверка Соболя 2^8
    sys.path[:0] = [str(SRC), str(SCRIPTS)]
    import numpy as np, gamma_margins as g
    from paths import scale
    t_cl, t_g = [], []
    for seed in range(101, 106):
        r = g.row(g.build_cluster(8, 0.1, 0.5, scale(100000), seed), ps=(95,))
        t_cl.append(r["tau_power_s"]); t_g.append(r["gamma_95"])
    mc = f"Разброс по 5 зёрнам раскладок (n = {scale(100000)}): τ* кластера {np.mean(t_cl):.1f} ± {np.std(t_cl, ddof=1):.2f} с, γ_95 {np.mean(t_g):.3f} ± {np.std(t_g, ddof=1):.4f}."
    sob = next(iter(sorted(out.glob("sobol_power_m8_n*.json"))), None)
    if sob:
        S = json.load(open(sob, encoding="utf-8")); st = S["ST"][S["factors"].index("Rk")]
        sob_ok = abs(st - 0.82) <= (0.05 if a.quick else 0.005)
        mc += f" Полный индекс Соболя R_k при 2^8: {st:.3f} (статья 0,82): {'да' if sob_ok else 'НЕТ'}."
        ok_all &= sob_ok
    if a.from_raw:
        rc, dt, tail = run(["src/sigma_units.py"], env); print("sigma_units из сырых рядов:", "OK" if rc == 0 else tail)
        import pandas as pd
        n = pd.read_csv(out / "sigma_units.csv", encoding="utf-8-sig"); o = pd.read_csv(ROOT / "data/derived/sigma_units.csv", encoding="utf-8-sig")
        same = len(n) == len(o) and np.allclose(n.sigma_K, o.sigma_K, rtol=1e-4)
        mc += f" Пересчёт sigma_units.csv из сырых рядов совпал с data/derived: {'да' if same else 'НЕТ'}."
        ok_all &= same and rc == 0
    ok_all &= not bad
    rep = [f"# Результат reproduce.py ({'быстрый' if a.quick else 'полный'} режим)", "",
           f"Проверено чисел статьи: {len(rows)} из {len(ref)}; не сошлось: {len(bad)}; не проверялось (нет результатов): {len(skipped)} {skipped}", "", mc, ""] + lines
    (out / "REPRODUCE_REPORT.md").write_text("\n".join(rep), encoding="utf-8")
    print("\n".join(rep))
    print("ИТОГ:", "ВСЁ СОШЛОСЬ" if ok_all else "ЕСТЬ РАСХОЖДЕНИЯ")
    sys.exit(0 if ok_all else 1)


if __name__ == "__main__":
    main()
