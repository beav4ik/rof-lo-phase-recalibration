# -*- coding: utf-8 -*-
"""Рисунки статьи. Данные: beta_table.csv, gamma_margins.json, regimes_point.json (каталог ZHRE_IN, по умолчанию results_check/, если там нет – results/).
Рис. 1 – схема; рис. 2 – beta(N,kappa) и интервал от порога; рис. 3 – интервалы по режимам."""
import _bootstrap  # noqa: F401
import os, json, csv
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Circle, FancyBboxPatch
from matplotlib.ticker import FuncFormatter, NullFormatter

from paths import OUT as _OUT, REFERENCE, FIGURES
D = str(_OUT) if os.path.exists(os.path.join(_OUT, "regimes_point.json")) else str(REFERENCE)
OUT = str(_OUT / "figures")
os.makedirs(OUT, exist_ok=True)
plt.rcParams.update({"font.family": "serif", "font.serif": ["Times New Roman", "DejaVu Serif"], "mathtext.fontset": "stix",
                     "font.size": 8.5, "axes.labelsize": 9, "xtick.labelsize": 8, "ytick.labelsize": 8.5, "legend.fontsize": 8,
                     "axes.grid": True, "grid.alpha": 0.3, "savefig.dpi": 300})
CM = 1 / 2.54
C1, C2, C3 = "#c0392b", "#2471a3", "#566573"
def comma(v, _=None): return f"{v:.10g}".replace(".", ",")

# ---------- рис. 1: схемы ----------
fig, (a, b) = plt.subplots(1, 2, figsize=(13 * CM, 6.0 * CM))
rng = np.random.default_rng(3)
def pts(n, R, c=(0, 0)):
    r = R * np.sqrt(rng.random(n)); t = rng.random(n) * 2 * np.pi
    return c[0] + r * np.cos(t), c[1] + r * np.sin(t)
def box(ax, xy, w, h, txt):
    ax.add_patch(FancyBboxPatch((xy[0] - w / 2, xy[1] - h / 2), w, h, boxstyle="round,pad=0.02", fc="#d6e4f0", ec="#1f2d3d", lw=0.8))
    ax.text(xy[0], xy[1], txt, ha="center", va="center", fontsize=7.5)
# а) кластер
a.set_xlim(-4.6, 2.8); a.set_ylim(-2.7, 2.7); a.set_aspect("equal"); a.axis("off"); a.grid(False)
box(a, (-3.6, 0), 1.7, 0.9, "Центральный\nблок")
a.plot([-2.75, 0], [0, 0], color="#1f2d3d", lw=1.8); a.text(-1.4, 0.2, "$L_{0}$", ha="center", fontsize=9)
a.add_patch(Circle((0, 0), 2.1, fc="none", ec=C3, ls="--", lw=0.8))
x, y = pts(8, 2.0)
for xi, yi in zip(x, y):
    a.plot([0, xi], [0, yi], color=C2, lw=0.7); a.plot(xi, yi, "o", color=C2, ms=4)
a.plot([0], [0], "s", color="#1f2d3d", ms=6); a.text(-0.15, -0.3, "узел кластера", ha="right", va="top", fontsize=7)
a.plot([0.9], [-1.3], "*", color=C1, ms=10); a.text(1.05, -1.65, "абонент", fontsize=7, color=C1)
a.annotate("", xy=(-1.48, 1.48), xytext=(0, 0), arrowprops=dict(arrowstyle="->", color=C3, lw=0.8)); a.text(-1.0, 1.35, "$R$", fontsize=9, color=C3)
a.text(x[0] / 2 + 0.1, y[0] / 2 + 0.12, "$L_{i}$", fontsize=9, color=C2)
a.set_title("а", fontsize=9, y=-0.02)
# б) одноярусная
b.set_xlim(-2.6, 2.6); b.set_ylim(-2.6, 2.6); b.set_aspect("equal"); b.axis("off"); b.grid(False)
b.add_patch(Circle((0, 0), 2.3, fc="none", ec=C3, ls="--", lw=0.8))
x, y = pts(8, 2.2)
for xi, yi in zip(x, y):
    b.plot([0, xi], [0, yi], color=C2, lw=0.7); b.plot(xi, yi, "o", color=C2, ms=4)
b.plot([0], [0], "s", color="#1f2d3d", ms=7); b.text(0.12, -0.2, "Центральный\nблок", ha="left", va="top", fontsize=7)
b.annotate("", xy=(-1.63, 1.63), xytext=(0, 0), arrowprops=dict(arrowstyle="->", color=C3, lw=0.8)); b.text(-1.2, 1.45, "$R$", fontsize=9, color=C3)
b.set_title("б", fontsize=9, y=-0.02)
fig.tight_layout(pad=0.3); fig.savefig(os.path.join(OUT, "fig_scheme.png")); plt.close(fig)

# ---------- рис. 2: beta и порог ----------
rows = list(csv.DictReader(open(os.path.join(D, "beta_table.csv"), encoding="utf-8")))
G = json.load(open(os.path.join(D, "gamma_margins.json"), encoding="utf-8"))
fig, (a, b) = plt.subplots(1, 2, figsize=(15 * CM, 6.2 * CM))
for N, st in ((4, ":"), (8, "-"), (16, "--"), (32, "-.")):
    r = [x for x in rows if int(x["N"]) == N and 0 < float(x["kappa"]) < 1e4]
    a.semilogx([float(x["kappa"]) for x in r], [float(x["beta_exact"]) for x in r], st, color=C1, lw=1.4, label=f"$N$ = {N}")
a.set_xlabel("$\\kappa = R/\\ell$"); a.set_ylabel("$\\beta(N,\\kappa)$"); a.legend(loc="upper right")
a.xaxis.set_major_formatter(FuncFormatter(comma)); a.set_xlabel("а) $\\kappa = R/\\ell$")
T = G["threshold"]; thr = [0.5, 1.0, 2.0, 3.0]
for sch, col, lab in (("cluster", C1, "кластер"), ("single", C2, "одноярусная")):
    b.plot(thr, [T[f"{sch}|{t}"]["tau_power_s"] for t in thr], "o-", color=col, lw=1.4, ms=4, label=f"{lab}, средняя мощность")
    b.plot(thr, [T[f"{sch}|{t}"]["tau_95_s"] for t in thr], "s--", color=col, lw=1.2, ms=4, mfc="white", label=f"{lab}, надёжность 95 %")
b.set_yscale("log"); b.yaxis.set_major_formatter(FuncFormatter(comma)); b.yaxis.set_minor_formatter(NullFormatter())
b.set_xlabel("б) Порог потери $G_{0}$, дБ"); b.set_ylabel("Интервал, с"); b.set_xticks(thr); b.set_xticklabels([comma(t) for t in thr])
b.set_ylim(0.3, 400); b.legend(loc="center right", fontsize=6.8)
fig.tight_layout(pad=0.4, w_pad=0.8); fig.savefig(os.path.join(OUT, "fig_beta.png")); plt.close(fig)

# ---------- рис. 3: режимы ----------
RG = json.load(open(os.path.join(D, "regimes_point.json"), encoding="utf-8"))
regs = [("Воздушный кабель, tau_c=120 с", "Воздушный\nкабель,\n$\\tau_{c}$ = 120 с"), ("Воздушный кабель, tau_c=730 с", "Воздушный\nкабель,\n$\\tau_{c}$ = 730 с"),
        ("Подземный, консервативный грунт", "Подземный,\nгрунт\nконсерв."), ("Подземный, базовый грунт", "Подземный,\nгрунт\nбазовый")]
fig, ax = plt.subplots(figsize=(12.5 * CM, 7.2 * CM))
cats = ["ETSI,\n0,5 °C/мин"] + [r[1] for r in regs]
for i in range(len(cats)):
    for crit, dx, mfc in (("power", -0.12, C1), ("p95", 0.12, "white")):
        cl = RG[f"cluster|{crit}|SMF-28"]
        if i == 0:
            ax.plot([i + dx], [cl["ETSI_s"]], "o", color=C1, mfc=mfc, ms=6, zorder=4)
        else:
            c = cl[regs[i - 1][0]]
            ax.plot([i + dx, i + dx], [c["p05"], c["p95"]], color=C1, lw=1.6, zorder=3)
            ax.plot([i + dx], [c["median"]], "o", color=C1, mfc=mfc, ms=6, zorder=4)
    sg = RG["single|power|SMF-28"]
    if i == 0:
        ax.plot([i + 0.32], [sg["ETSI_s"]], "D", color=C3, ms=5, zorder=4)
    else:
        c = sg[regs[i - 1][0]]
        ax.plot([i + 0.32, i + 0.32], [c["p05"], c["p95"]], color=C3, lw=1.4, zorder=3); ax.plot([i + 0.32], [c["median"]], "D", color=C3, ms=5, zorder=4)
ax.set_yscale("log"); ax.set_ylim(0.3, 4e5); ax.yaxis.set_major_formatter(FuncFormatter(comma)); ax.yaxis.set_minor_formatter(NullFormatter())
ax.set_xticks(range(len(cats))); ax.set_xticklabels(cats); ax.grid(axis="x", visible=False); ax.set_xlim(-0.55, len(cats) - 0.4)
ax.set_ylabel("Интервал перекалибровки, с")
ax.plot([], [], "o", color=C1, label="кластер, средняя мощность"); ax.plot([], [], "o", color=C1, mfc="white", label="кластер, надёжность 95 %"); ax.plot([], [], "D", color=C3, label="одноярусная, средняя мощность")
ax.legend(loc="upper left", fontsize=7.5)
fig.tight_layout(pad=0.4); fig.savefig(os.path.join(OUT, "fig_modes.png")); plt.close(fig)
print(sorted(os.listdir(OUT)))
