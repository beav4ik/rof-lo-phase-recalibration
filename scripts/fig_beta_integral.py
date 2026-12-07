# -*- coding: utf-8 -*-
"""Рис. 2 статьи (интегральная модель B, k = 1,4).
а) beta(N, kappa) = c k R sigma*, порог 1 дБ, eps = 0 (kappa = R/l): интегральная (PairQuad, сплошные) и точечная (quad, тонкий штрих).
б) tau* от порога G0: кластер R = 100 м, l = 500 м, N = 8, веса радиолинии, 100000 конфигураций, зерно 101 (ансамбль build_k_cache.py),
   сплошная – по средней мощности, штрих – по 95-му процентилю потери по конфигурациям (как conf_percentiles.py), tau = 2 sigma/v, v = 0,5 К/мин.
   Серым – точечная модель.
Запуск: python scripts/fig_beta_integral.py [--quick] [--workers N]
Результаты: fig_beta_integral.json (сохранение после каждой точки, повторный запуск продолжает), fig_beta_cache.npz (матрицы Q ансамбля; если файла нет,
пересчитывается), figures/fig_beta_integral.png/.svg (в режиме --quick – с суффиксом _quick, json и кэш тоже)."""
import _bootstrap  # noqa: F401
import os, sys, json, math, time, argparse
import numpy as np
from multiprocessing import Pool
from scipy.optimize import brentq
from paths import CACHE
from core_integral import (HERE, C_PHI, PairQuad, cluster_ens_xy, kmat_integral, qmat_from_K, pair_weights,
                    loss_cfg, beta_point, V_ETSI)

K = 1.4; R = 0.1; ELL = 0.5; N0 = 8


# ------------------------------------------------------------------ рабочие функции (на верхнем уровне – для multiprocessing со spawn)
def work_beta(args):
    kappa, Ns, nq = args
    q = PairQuad(R, R / kappa, K, "B", nq, nq)
    return kappa, {str(N): C_PHI * K * R * q.sigma_star(N, 1.0) for N in Ns}


def work_kmat(args):
    sub, ell = args
    return qmat_from_K(kmat_integral(sub, ell, K, "B"))


def solve(f, lo=1e-6, hi=30.0):
    return math.exp(brentq(lambda ls: f(math.exp(ls)), math.log(lo), math.log(hi), xtol=1e-10, rtol=1e-11))


def tau_both(Q, W, G0):
    """tau по средней мощности и по p95 потери по конфигурациям (с), как conf_percentiles.stats"""
    sp = solve(lambda s: -10 * math.log10(float(np.einsum("nij,nij->n", W, np.exp(-0.5 * (C_PHI * s) ** 2 * Q)).mean())) - G0)
    try:
        s95 = solve(lambda s: float(np.percentile(loss_cfg(Q, W, s), 95)) - G0)
    except ValueError:
        s95 = float("nan")
    return dict(sigma_power_mK=sp * 1e3, tau_power_s=2 * sp / V_ETSI, sigma_p95_mK=s95 * 1e3, tau_p95_s=2 * s95 / V_ETSI)


def split_ens(E, parts):
    idx = np.array_split(np.arange(E["n"]), parts)
    return [dict(r=E["r"][i], th=E["th"][i], xi=E["xi"][i], N=E["N"], n=len(i)) for i in idx]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true"); ap.add_argument("--workers", type=int, default=1)
    a = ap.parse_args()
    quick, W_ = a.quick, max(1, a.workers)
    sfx = "_quick" if quick else ""
    os.makedirs(CACHE, exist_ok=True); os.makedirs(os.path.join(HERE, "figures"), exist_ok=True)
    jpath = os.path.join(HERE, f"fig_beta_integral{sfx}.json"); cpath = os.path.join(CACHE, f"fig_beta_cache{sfx}.npz")
    if quick:
        KAPPAS = [0.05, 0.2, 2.0, 10.0, 20.0]; NS = [4, 8, 16, 32]; NQ = 8; NCFG = 3000; G0S = [0.5, 1.0, 2.0, 3.0]
    else:
        KAPPAS = [0.05, 0.07, 0.1, 0.14, 0.2, 0.3, 0.5, 0.7, 1.0, 1.4, 2.0, 3.0, 5.0, 7.0, 10.0, 14.0, 20.0]
        NS = [4, 8, 16, 32]; NQ = 20; NCFG = 100000; G0S = [0.25, 0.5, 0.75, 1.0, 1.25, 1.5, 1.75, 2.0, 2.25, 2.5, 3.0]
    res = json.load(open(jpath, encoding="utf-8")) if os.path.exists(jpath) else {}
    meta = dict(quick=quick, kappas=KAPPAS, Ns=NS, nquad=NQ, ncfg=NCFG, G0s=G0S, k=K, R_km=R, ell_km=ELL)
    if res.get("meta") not in (None, meta):
        print("ВНИМАНИЕ: fig_beta_integral%s.json получен с другими параметрами – удалите его для пересчёта" % sfx); sys.exit(1)
    res["meta"] = meta
    def save():
        tmp = jpath + ".tmp"
        json.dump(res, open(tmp, "w", encoding="utf-8"), ensure_ascii=False, indent=1, default=float); os.replace(tmp, jpath)
    save()
    t0 = time.time()
    pool = Pool(W_) if W_ > 1 else None
    imap = (lambda f, it: pool.imap_unordered(f, it)) if pool else (lambda f, it: map(f, it))

    # ---------------- панель а
    res.setdefault("a_int", {}); res.setdefault("a_pt", {})
    for kp in KAPPAS:
        for N in NS:
            res["a_pt"].setdefault(f"{kp}|{N}", beta_point(N, kp, 0.0))
    save()
    todo = [(kp, NS, NQ) for kp in KAPPAS if str(kp) not in res["a_int"]]
    todo.sort(key=lambda t: -t[0])          # большие kappa дольше
    for kp, row in imap(work_beta, todo):
        res["a_int"][str(kp)] = row; save()
        print(f"[а] kappa={kp}: " + ", ".join(f"N={N}: {row[str(N)]:.3f}" for N in NS), f"({time.time()-t0:.0f} с)", flush=True)

    # ---------------- панель б
    if True:
        if os.path.exists(cpath):
            c = np.load(cpath); Qi, Qp, wa = c["Qi"], c["Qp"], c["a"]
        else:
            E = cluster_ens_xy(N0, R, NCFG, 101)
            L = K * E["r"]
            Kp = L[:, :, None] * L[:, None, :] * np.exp(-E["dist"] / ELL)          # точечная (как build_k_cache.K_point)
            Qp = qmat_from_K(Kp)
            parts = split_ens(E, max(W_ * 4, 1) if W_ > 1 else max(NCFG // 5000, 1))
            print(f"[б] матрицы K_ij интегральной модели: {NCFG} конфигураций, {len(parts)} кусков ...", flush=True)
            chunks = [None] * len(parts)
            if pool:
                chunks = pool.map(work_kmat, [(p, ELL) for p in parts])
            else:
                chunks = [work_kmat((p, ELL)) for p in parts]
            Qi = np.concatenate(chunks); wa = E["a"]
            np.savez(cpath, Qi=Qi, Qp=Qp, a=wa)
            print(f"[б] готово ({time.time()-t0:.0f} с)", flush=True)
    Wt = pair_weights(wa)
    res.setdefault("b_int", {}); res.setdefault("b_pt", {})
    for G0 in G0S:
        kk = f"{G0}"
        if kk not in res["b_int"]:
            res["b_int"][kk] = tau_both(Qi, Wt, G0); res["b_pt"][kk] = tau_both(Qp, Wt, G0); save()
            r = res["b_int"][kk]; p = res["b_pt"][kk]
            print(f"[б] G0={G0}: интегр. power {r['tau_power_s']:.1f} с, p95 {r['tau_p95_s']:.1f} с; точечн. power {p['tau_power_s']:.1f} с, p95 {p['tau_p95_s']:.1f} с", flush=True)
    if pool: pool.close(); pool.join()
    res["time_s"] = time.time() - t0; save()

    selfcheck(res, quick)
    plot(res, sfx)
    print(f"Время: {time.time()-t0:.0f} с")


def selfcheck(res, quick):
    print("\n=== Самопроверка (допуск 2 %%%s) ===" % ("; в --quick ансамбль мал, расхождение по панели б ожидаемо" if quick else ""))
    def chk(name, val, ref, tol=0.02):
        d = val / ref - 1
        print(f"{name:28s} {val:9.4f}  ожид. {ref:8.4f}  откл. {d*100:+.2f} %  {'OK' if abs(d) <= tol else 'РАСХОЖДЕНИЕ'}")
    ai, ap_ = res["a_int"], res["a_pt"]
    chk("beta_int(8; 0,2)", ai["0.2"]["8"], 1.87)
    chk("beta_int(8; 10)", ai["10.0"]["8"], 1.96)
    chk("beta_point(8; 0,2)", ap_["0.2|8"], 1.449)
    chk("beta_point(8; 10)", ap_["10.0|8"], 0.747)
    if "1.0" in res["b_int"]:
        chk("tau_int power, 1 дБ, с", res["b_int"]["1.0"]["tau_power_s"], 103.1)
        chk("tau_int p95, 1 дБ, с", res["b_int"]["1.0"]["tau_p95_s"], 80.4)
    print("справочно (текст статьи): beta_int(8;0,05)=2,24; min 1,40 при kappa~2; beta_point(8;0)=2,49, (1)=0,94, (10)=0,75;")
    print("точечная, кластер, power: 0,5/1/2/3 дБ -> 56/80/120/157 с. Здесь:",
          " / ".join(f"{g}: {res['b_pt'][g]['tau_power_s']:.0f}" for g in ("0.5", "1.0", "2.0", "3.0") if g in res["b_pt"]))
    if "2.0" in ai: print("beta_int(8; 2) =", round(ai["2.0"]["8"], 3))


def plot(res, sfx):
    import matplotlib; matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.ticker import FuncFormatter
    comma = FuncFormatter(lambda v, p: ("%g" % v).replace(".", ","))
    meta = res["meta"]; KS = meta["kappas"]; NS = meta["Ns"]
    cols = {4: "#1b9e77", 8: "#d95f02", 16: "#7570b3", 32: "#e7298a"}
    fig, ax = plt.subplots(1, 2, figsize=(11, 4.2))
    a = ax[0]
    for N in NS:
        a.plot(KS, [res["a_int"][str(k)][str(N)] for k in KS], "-", color=cols[N], lw=1.8 if N == 8 else 1.4, label=f"N = {N}")
        a.plot(KS, [res["a_pt"][f"{k}|{N}"] for k in KS], "--", color=cols[N], lw=0.8)
    a.plot([], [], "k-", lw=1.5, label="интегральная модель"); a.plot([], [], "k--", lw=0.8, label="точечная модель")
    a.set_xscale("log"); a.set_xlabel("$\\kappa = R/\\ell$"); a.set_ylabel("$\\beta(N,\\kappa)$")
    a.xaxis.set_major_formatter(comma); a.yaxis.set_major_formatter(comma)
    a.grid(alpha=.3, which="both"); a.legend(fontsize=8); a.set_title("а)", loc="left")
    b = ax[1]
    g = sorted(float(x) for x in res["b_int"]); gs = [str(x) for x in g]
    b.plot(g, [res["b_pt"][k]["tau_power_s"] for k in gs], "-", color="0.6", lw=0.9, label="точечная, ср. мощность")
    b.plot(g, [res["b_pt"][k]["tau_p95_s"] for k in gs], "--", color="0.6", lw=0.9, label="точечная, 95-й процентиль")
    b.plot(g, [res["b_int"][k]["tau_power_s"] for k in gs], "-", color="C0", lw=1.8, label="интегральная, ср. мощность")
    b.plot(g, [res["b_int"][k]["tau_p95_s"] for k in gs], "--", color="C0", lw=1.8, label="интегральная, 95-й процентиль")
    b.set_xlabel("порог потери $G_0$, дБ"); b.set_ylabel("допустимый интервал $\\tau^*$, с")
    b.xaxis.set_major_formatter(comma); b.yaxis.set_major_formatter(comma)
    b.grid(alpha=.3); b.legend(fontsize=8); b.set_title("б)", loc="left")
    plt.tight_layout()
    for ext in ("png", "svg"):
        fn = os.path.join(HERE, "figures", f"fig_beta_integral{sfx}.{ext}")
        plt.savefig(fn, dpi=300) if ext == "png" else plt.savefig(fn)
        print("записан", fn)


if __name__ == "__main__":
    main()
