# -*- coding: utf-8 -*-
"""Рис. 3 статьи: интервалы по рядам температуры. Подземный кабель – прямой расчет без экстраполяции (regimes_direct.json),
воздушный кабель и испытательный режим – regimes_integral.json. Сначала запускается regimes_direct.py.
Запуск: python scripts/fig_modes_direct.py. Выход: fig_modes_direct.png в ZHRE_OUT."""
import _bootstrap  # noqa: F401
import json
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter, NullFormatter
from paths import OUT as OUT_DIR, find_result
J = json.load(open(find_result("regimes_direct.json"), encoding="utf-8"))
R10 = json.load(open(find_result("regimes_integral.json"), encoding="utf-8"))
def cell(key):
    """воздушный кабель – как в табл. 4 (regimes_integral.json), подземный – прямой расчет по лагам до 60 сут"""
    old = R10[{"кластер95": "cluster|p95|SMF-28", "кластер_ср": "cluster|power|SMF-28", "одноярусная95": "single|p95|SMF-28"}[key]]
    c = {"ETSI_s": old["ETSI_s"], "120": old["Воздушный кабель, tau_c=120 с"], "730": old["Воздушный кабель, tau_c=730 с"]}
    for lab, k in (("конс", "грунт_консервативный"), ("баз", "грунт_базовый")):
        d = J[k][key]["прямо"]; c[lab] = dict(median=d["медиана"], p05=d["p5"], p95=d["p95"])
    return c
RG = {"cluster|p95|SMF-28": cell("кластер95"), "cluster|power|SMF-28": cell("кластер_ср"), "single|p95|SMF-28": cell("одноярусная95")}
plt.rcParams.update({"font.family": "serif", "font.serif": ["Times New Roman", "DejaVu Serif"], "mathtext.fontset": "stix",
                     "font.size": 8.5, "axes.labelsize": 9, "xtick.labelsize": 8, "ytick.labelsize": 8.5, "legend.fontsize": 7.5,
                     "axes.grid": True, "grid.alpha": 0.3, "savefig.dpi": 300})
CM = 1 / 2.54; C1, C3 = "#c0392b", "#566573"
comma = lambda v, _=None: f"{v:.10g}".replace(".", ",")
regs = [("120", "Воздушный\nкабель,\n$\\tau_{c}$ = 120 с"), ("730", "Воздушный\nкабель,\n$\\tau_{c}$ = 730 с"),
        ("конс", "Подземный,\nгрунт\nконсерв."), ("баз", "Подземный,\nгрунт\nбазовый")]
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
fig.savefig(OUT_DIR / "fig_modes_direct.png")
print({k: {a: (b if a=="ETSI_s" else round(b["median"], 1)) for a, b in v.items()} for k, v in RG.items()})
