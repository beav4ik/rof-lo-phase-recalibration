# -*- coding: utf-8 -*-
"""Рис. 3 статьи: интервалы по режимам температуры.
Данные: regimes_integral.json (пересчёт табл. 4, regimes_integral.py).
Выход: figures/fig_modes_integral.png/.svg. Самопроверка: числа на рисунке совпадают с табл. 4."""
import _bootstrap  # noqa: F401
import os, json
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter, NullFormatter
from paths import OUT, find_result
RG = json.load(open(find_result("regimes_integral.json"), encoding="utf-8"))
plt.rcParams.update({"font.family": "serif", "font.serif": ["Times New Roman", "DejaVu Serif"], "mathtext.fontset": "stix",
                     "font.size": 8.5, "axes.labelsize": 9, "xtick.labelsize": 8, "ytick.labelsize": 8.5, "legend.fontsize": 7.5,
                     "axes.grid": True, "grid.alpha": 0.3, "savefig.dpi": 300})
CM = 1 / 2.54; C1, C3 = "#c0392b", "#566573"
comma = lambda v, _=None: f"{v:.10g}".replace(".", ",")
regs = [("Воздушный кабель, tau_c=120 с", "Воздушный\nкабель,\n$\\tau_{c}$ = 120 с"), ("Воздушный кабель, tau_c=730 с", "Воздушный\nкабель,\n$\\tau_{c}$ = 730 с"),
        ("Подземный, консервативный грунт", "Подземный,\nгрунт\nконсерв."), ("Подземный, базовый грунт", "Подземный,\nгрунт\nбазовый †")]
cats = ["ETSI,\n0,5 °C/мин"] + [r[1] for r in regs]
fig, ax = plt.subplots(figsize=(12.5 * CM, 7.2 * CM))
for i in range(len(cats)):
    for crit, dx, mfc in (("p95", -0.12, C1), ("power", 0.12, "white")):
        cl = RG[f"cluster|{crit}|SMF-28"]
        if i == 0: ax.plot([i + dx], [cl["ETSI_s"]], "o", color=C1, mfc=mfc, ms=6, zorder=4); continue
        c = cl[regs[i - 1][0]]
        ls = ":" if c.get("frac_extrapolated", 0) > 0.5 else "-"
        ax.plot([i + dx] * 2, [c["p05"], c["p95"]], color=C1, lw=1.6, ls=ls, zorder=3)
        ax.plot([i + dx], [c["median"]], "o", color=C1, mfc=mfc, ms=6, zorder=4)
    sg = RG["single|p95|SMF-28"]
    if i == 0: ax.plot([i + 0.32], [sg["ETSI_s"]], "D", color=C3, ms=5, zorder=4)
    else:
        c = sg[regs[i - 1][0]]
        ax.plot([i + 0.32] * 2, [c["p05"], c["p95"]], color=C3, lw=1.4, zorder=3); ax.plot([i + 0.32], [c["median"]], "D", color=C3, ms=5, zorder=4)
ax.set_yscale("log"); ax.set_ylim(0.3, 4e5); ax.yaxis.set_major_formatter(FuncFormatter(comma)); ax.yaxis.set_minor_formatter(NullFormatter())
ax.set_xticks(range(len(cats))); ax.set_xticklabels(cats); ax.grid(axis="x", visible=False); ax.set_xlim(-0.55, len(cats) - 0.4)
ax.set_ylabel("Интервал перекалибровки, с")
ax.plot([], [], "o", color=C1, label="кластер, 95-й процентиль"); ax.plot([], [], "o", color=C1, mfc="white", label="кластер, средняя мощность")
ax.plot([], [], "D", color=C3, label="одноярусная, 95-й процентиль")
ax.legend(loc="upper left")
fig.tight_layout(pad=0.4)
os.makedirs(os.path.join(OUT, "figures"), exist_ok=True)
for ext in ("png", "svg"): fig.savefig(os.path.join(OUT, "figures", f"fig_modes_integral.{ext}"))
# самопроверка против табл. 4 статьи
exp = {("p95", 0): 746.8, ("p95", 1): 1015.8, ("p95", 2): 20511.1, ("p95", 3): 132643.1, ("power", 0): 1089.7, ("power", 1): 1336.4}
ok = all(abs(RG[f"cluster|{k}|SMF-28"][regs[j][0]]["median"] - v) < 0.1 for (k, j), v in exp.items())
ok &= abs(RG["cluster|p95|SMF-28"]["ETSI_s"] - 80.44) < 0.01 and abs(RG["single|p95|SMF-28"]["ETSI_s"] - 1.797) < 0.001
print("Самопроверка:", "OK" if ok else "ОШИБКА")
