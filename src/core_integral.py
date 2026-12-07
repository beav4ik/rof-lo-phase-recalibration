# -*- coding: utf-8 -*-
"""
core_integral.py – ядро интегральной модели дрейфа ветвей.

Ковариация K_ij по формуле (5) статьи для произвольных трасс, прямая ветвь (7), радиальные трассы из общей точки,
квадратура E[eta] по (S4) для одноярусной схемы и кластера, критическое sigma*.

Единицы: длины – км, температура – К, K_ij – км^2 при sigma_T = 1 К (K_ij = sigma_T^2 * I_ij).
Фаза узла: phi_i = 2 pi f alpha theta_i, theta_i = int_{Gamma_i} dT dl (км*К), коэффициент c_phi = 2 pi f alpha, рад/(км*К).
Точечная модель: theta_i = L_i dT_i.

Геометрия трасс при k > 1 (модель «B»): трасса к узлу i – прямая от общей точки длиной L_i = k r_i в направлении узла,
то есть радиальная раскладка, растянутая в k раз (расстояния между точками разных трасс тоже в k раз).
Модель «A»: кабель длиннее хорды в k раз, а коррелированность определяется расстоянием по хорде (точка кабеля на хорде в s/k):
K_ij^A = k^2 * I_ij(r_i, r_j, угол).
"""
import math, json, os
import numpy as np
from scipy.optimize import brentq
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
from paths import OUT, CACHE, find_result
from core import (V_ETSI, ALPHA_SMF, ALPHA_TS, F0, phases, eta_inst, loss_stat, tau_etsi, dump as _dump14)

HERE = str(OUT)                                          # каталог результатов
C_PHI = 2 * math.pi * F0 * ALPHA_SMF * 1e-12            # рад/(км*К), ~33,3
Q_GL = 6
_X, _W = np.polynomial.legendre.leggauss(Q_GL)
_X = 0.5 * (_X + 1.0); _W = 0.5 * _W                    # на [0,1]


def dump(obj, name):
    p = os.path.join(HERE, name)
    with open(p, "w", encoding="utf-8") as fh:
        json.dump(obj, fh, indent=1, ensure_ascii=False, default=float)
    return p


# ---------------------------------------------------------------- (7) статьи
def g_func(x):
    """g(x) = 2 (x - 1 + e^-x) / x^2;  g -> 1 - x/3 при x -> 0"""
    x = np.asarray(x, dtype=float)
    small = x < 1e-3
    xs = np.where(small, 1.0, x)
    val = 2 * (xs - 1 + np.exp(-xs)) / xs ** 2
    return np.where(small, 1 - x / 3 + x ** 2 / 12, val)


def K_straight_exact(L, ell):
    """(7) статьи: K_ii / sigma_T^2 = 2 l^2 (L/l - 1 + e^{-L/l}) = L^2 g(L/l)"""
    L = np.asarray(L, dtype=float)
    return 2 * ell ** 2 * (L / ell - 1 + np.exp(-L / ell))


# ---------------------------------------------------------------- (5) статьи для произвольных трасс (ломаные)
def _seg_panels(P0, P1, ell, panel_max):
    """GL-узлы и веса вдоль отрезка P0->P1; панели длиной <= panel_max*ell"""
    d = P1 - P0
    L = float(np.linalg.norm(d))
    npan = max(1, int(math.ceil(L / (panel_max * ell))))
    t = (np.arange(npan)[:, None] + _X[None, :]) / npan
    pts = P0[None, None, :] + t[:, :, None] * d[None, None, :]
    w = np.broadcast_to(_W[None, :] * L / npan, t.shape)
    return pts.reshape(-1, P0.size), w.reshape(-1), L, npan


def _rect_same_line(a1, a2, b1, b2, ell):
    """точный ∫_{a1}^{a2}∫_{b1}^{b2} exp(-|s-t|/ell) dt ds (оба интервала на одной прямой, координаты вдоль неё)"""
    F2 = lambda u: np.abs(u) + np.exp(-np.abs(u))
    return ell ** 2 * (F2((a2 - b1) / ell) - F2((a1 - b1) / ell) - F2((a2 - b2) / ell) + F2((a1 - b2) / ell))


def kij_polylines(PA, PB, ell, panel_max=1.0, same=False):
    """K_ij / sigma_T^2 по (5) статьи для ломаных PA, PB (массивы вершин (m,2) или (m,3), км).
    Двойной интеграл по сегментным парам: GL с панелями <= panel_max*ell; пара «сегмент с самим собой» (если same=True) –
    точная формула (7) статьи-типа, поэтому излом экспоненты на диагонали не даёт ошибки.
    Для тождественных трасс (same=True) нужно передавать одну и ту же ломаную как PA и PB."""
    PA = np.asarray(PA, float); PB = np.asarray(PB, float)
    segA = [(PA[i], PA[i + 1]) for i in range(len(PA) - 1)]
    segB = [(PB[i], PB[i + 1]) for i in range(len(PB) - 1)]
    cacheA = [_seg_panels(p0, p1, ell, panel_max)[:2] for p0, p1 in segA]
    cacheB = [_seg_panels(p0, p1, ell, panel_max)[:2] for p0, p1 in segB]
    tot = 0.0
    for ia, (xa, wa) in enumerate(cacheA):
        for ib, (xb, wb) in enumerate(cacheB):
            if same and ia == ib:
                L = float(np.linalg.norm(segA[ia][1] - segA[ia][0]))
                tot += float(K_straight_exact(L, ell))
                continue
            d = np.sqrt(((xa[:, None, :] - xb[None, :, :]) ** 2).sum(-1))
            tot += float((wa[:, None] * wb[None, :] * np.exp(-d / ell)).sum())
    return tot


# ---------------------------------------------------------------- радиальные трассы из общей точки
def _node_groups(lo, hi, P):
    """P панелей по Q_GL узлов на [lo, hi] (массивы по парам). Возвращает узлы (n,P*Q) и веса."""
    L = (hi - lo)
    t = (np.arange(P)[:, None] + _X[None, :]).reshape(-1) / P          # (P*Q,)
    w = np.tile(_W, P) / P
    return lo[:, None] + L[:, None] * t[None, :], L[:, None] * w[None, :]


def I_rays(a, b, c, ell, panel=2.0):
    """I = ∫_0^a ds ∫_0^b dt exp(-sqrt(s^2+t^2-2 s t c)/ell), c = cos(угла между лучами).
    a, b, c – одномерные массивы одной длины (a, b – длины лучей, км). Точка излома подынтегральной функции
    t = s c (при 0 < s c < b) и s = b/c (при c>0, b/c < a) – границы групп панелей, поэтому GL-квадратура точна."""
    a = np.asarray(a, float); b = np.asarray(b, float); c = np.asarray(c, float)
    swap = a < b
    a, b = np.where(swap, b, a), np.where(swap, a, b)
    n = a.size
    Ps = max(1, int(math.ceil(a.max() / (panel * ell)))) if n else 1
    Pt = max(1, int(math.ceil(b.max() / (panel * ell)))) if n else 1
    cpos = c > 1e-12
    sb = np.where(cpos, np.minimum(a, b / np.where(cpos, c, 1.0)), a)         # граница по s
    s1, ws1 = _node_groups(np.zeros(n), sb, Ps)
    s2, ws2 = _node_groups(sb, a, Ps)
    s = np.concatenate([s1, s2], 1); ws = np.concatenate([ws1, ws2], 1)         # (n,S)
    m = np.clip(s * c[:, None], 0.0, b[:, None])                                # точка излома по t
    S = s.shape[1]
    out = np.zeros(n)
    # группы по t: [0,m] и [m,b]
    tq = (np.arange(Pt)[:, None] + _X[None, :]).reshape(-1) / Pt
    tw = np.tile(_W, Pt) / Pt
    for part in (0, 1):
        lo = np.zeros_like(m) if part == 0 else m
        hi = m if part == 0 else np.broadcast_to(b[:, None], m.shape)
        L = hi - lo
        t = lo[:, :, None] + L[:, :, None] * tq[None, None, :]                  # (n,S,T)
        d = np.sqrt(np.maximum(s[:, :, None] ** 2 + t ** 2 - 2 * s[:, :, None] * t * c[:, None, None], 0.0))
        f = np.exp(-d / ell)
        out += np.einsum("ns,nst,t,ns->n", ws, f, tw, L)
    return out


def I_rays_chunked(a, b, c, ell, chunk=256):
    a = np.atleast_1d(np.asarray(a, float)); b = np.atleast_1d(np.asarray(b, float)); c = np.atleast_1d(np.asarray(c, float))
    a, b, c = np.broadcast_arrays(a, b, c)
    out = np.empty(a.size)
    for i in range(0, a.size, chunk):
        sl = slice(i, i + chunk)
        out[sl] = I_rays(a.ravel()[sl], b.ravel()[sl], c.ravel()[sl], ell)
    return out.reshape(a.shape)


def Q_pair(L1, L2, cosang, ell, model="B", k=1.0):
    """Q = (Kii + Kjj - 2 Kij)/sigma_T^2, км^2, для радиальных трасс.
    model='B': трассы – лучи длиной L1, L2 (уже с коэффициентом k): K_ij = I(L1,L2,c).
    model='A': длины L = k r по кабелю, геометрия по хорде r = L/k: K_ij = k^2 I(L1/k, L2/k, c), K_ii = k^2 * 2 l^2 (r/l - 1 + e^{-r/l})."""
    L1 = np.asarray(L1, float); L2 = np.asarray(L2, float); cosang = np.asarray(cosang, float)
    if model == "B":
        Kii, Kjj = K_straight_exact(L1, ell), K_straight_exact(L2, ell)
        Kij = I_rays_chunked(L1, L2, cosang, ell)
    else:
        Kii, Kjj = k ** 2 * K_straight_exact(L1 / k, ell), k ** 2 * K_straight_exact(L2 / k, ell)
        Kij = k ** 2 * I_rays_chunked(L1 / k, L2 / k, cosang, ell)
    return Kii + Kjj - 2 * Kij, Kii, Kjj, Kij


def Q_point(L1, L2, dist_km, ell):
    """точечная модель (9): Q = L1^2 + L2^2 - 2 rho L1 L2, rho = exp(-d/l), d – расстояние между УЗЛАМИ"""
    return L1 ** 2 + L2 ** 2 - 2 * np.exp(-dist_km / ell) * L1 * L2


# ---------------------------------------------------------------- квадратура по парам узлов (S4)
class PairQuad:
    """Сетка (u1, u2, theta): u_i = r_i / R с плотностью 2u на [0,1], theta ~ U[0, pi].
    Q(u1,u2,theta) считается один раз, затем J(sigma) = sum_w exp(-(c_phi sigma)^2 Q / 2)."""

    def __init__(self, R_km, ell_km, k=1.4, model="B", nu=20, nth=20, kind="integral", c_phi=C_PHI):
        x, w = np.polynomial.legendre.leggauss(nu)
        u = 0.5 * (x + 1); wu = 0.5 * w * 2 * u                         # плотность 2u
        xt, wt = np.polynomial.legendre.leggauss(nth)
        th = 0.5 * np.pi * (xt + 1); wth = 0.5 * wt                     # плотность 1/pi * (pi/2) -> сумма весов 1
        U1, U2, TH = np.meshgrid(u, u, th, indexing="ij")
        W = wu[:, None, None] * wu[None, :, None] * wth[None, None, :]
        self.W = W.ravel(); self.c_phi = c_phi
        r1, r2, c = (R_km * U1).ravel(), (R_km * U2).ravel(), np.cos(TH).ravel()
        L1, L2 = k * r1, k * r2
        self.L1, self.L2 = L1, L2
        self.meta = dict(R_km=R_km, ell_km=ell_km, k=k, model=model, nu=nu, nth=nth, kind=kind)
        if kind == "point":
            dist = np.sqrt(np.maximum(r1 ** 2 + r2 ** 2 - 2 * r1 * r2 * c, 0.0))
            self.Q = Q_point(L1, L2, dist, ell_km)
            self.Kii = L1 ** 2; self.Kjj = L2 ** 2; self.Kij = None
        else:
            if model == "B":
                Q, Kii, Kjj, Kij = Q_pair(L1, L2, c, ell_km, "B")
            else:
                Q, Kii, Kjj, Kij = Q_pair(L1, L2, c, ell_km, "A", k)
            self.Q, self.Kii, self.Kjj, self.Kij = Q, Kii, Kjj, Kij
        self.Q_indep = self.Kii + self.Kjj                               # K_ij = 0
        self.Q_full = (np.sqrt(self.Kii) - np.sqrt(self.Kjj)) ** 2        # полная корреляция (левая граница)

    def J(self, sigma, which="Q"):
        Q = {"Q": self.Q, "indep": self.Q_indep, "full": self.Q_full}[which]
        return float(np.sum(self.W * np.exp(-0.5 * (self.c_phi * sigma) ** 2 * Q)))

    def Eeta(self, sigma, N, which="Q"):
        return 1.0 / N + (N - 1) / N * self.J(sigma, which)

    def sigma_star(self, N=8, G0=1.0, which="Q"):
        target = 10 ** (-G0 / 10)
        g = lambda ls: self.Eeta(math.exp(ls), N, which) - target
        return math.exp(brentq(g, math.log(1e-7), math.log(10.0), xtol=1e-12, rtol=1e-12))


def sigma_star_point_quad14(R_km, ell_km, N=8, k=1.4, G0=1.0, n=64):
    """контроль: точечная модель через quad (kappa = R/l)"""
    import quad
    b = quad.beta(N, R_km / ell_km, G0, n)      # beta = 2 pi f alpha k R sigma*
    return b / (C_PHI * k * R_km)


def sigma_asymptotic(R_km, ell_km, N=8, k=1.4, G0=1.0):
    """Асимптотика K_ij = 0, L >> l: J = phi(A')^2, A' = (c sigma)^2 l k R; Ap* из E=1/N+(N-1)/N J = 10^-G0/10 (приближение K_ij = 0, L >> l)"""
    target = 10 ** (-G0 / 10)
    Jt = (target - 1.0 / N) * N / (N - 1)
    phi = lambda a: 2 * (1 - (1 + a) * np.exp(-a)) / a ** 2
    Ap = brentq(lambda la: phi(math.exp(la)) ** 2 - Jt, math.log(1e-8), math.log(1e4), xtol=1e-13)
    Ap = math.exp(Ap)
    return math.sqrt(Ap) / (C_PHI * math.sqrt(ell_km * k * R_km))


# ================================================================ кластер с магистралью, независимая часть дрейфа
import quad
import cluster


def cluster_ens_xy(N, Rk, n, seed, h_m=cluster.H_REL_M, gamma=cluster.GAMMA_DB_KM):
    """тот же поток случайных чисел, что cluster.cluster_ens (u, th, ru, tu, затем нормальная выборка); с координатами.
"""
    rng = np.random.default_rng(seed)
    u = rng.random((n, N)); th = rng.random((n, N)) * 2 * np.pi
    r = Rk * np.sqrt(u)
    x, y = r * np.cos(th), r * np.sin(th)
    ru = Rk * np.sqrt(rng.random(n)); tu = rng.random(n) * 2 * np.pi
    sx, sy = ru * np.cos(tu), ru * np.sin(tu)
    xi = rng.standard_normal((n, N))
    d_km = np.sqrt((x - sx[:, None]) ** 2 + (y - sy[:, None]) ** 2 + (h_m / 1000.0) ** 2)
    a = (1.0 / d_km) * 10 ** (-gamma * d_km / 20.0)
    return dict(r=r, th=th, x=x, y=y, xi=xi, a=a, N=N, n=n,
                dist=np.hypot(x[:, :, None] - x[:, None, :], y[:, :, None] - y[:, None, :]))


def thetas_point(E, ell, k=1.4):
    cov = np.exp(-E["dist"] / ell) + 1e-9 * np.eye(E["N"])
    z = np.einsum("nij,nj->ni", np.linalg.cholesky(cov), E["xi"])
    return k * E["r"] * z


def kmat_integral(E, ell, k=1.4, model="B"):
    """K_ij/sigma_T^2 (n,N,N) для радиальных трасс конфигураций E (км^2)"""
    N, n = E["N"], E["n"]
    iu, ju = np.triu_indices(N, 1)
    L = k * E["r"]
    c = np.cos(E["th"][:, iu] - E["th"][:, ju])
    Kij = Q_pair(L[:, iu].ravel(), L[:, ju].ravel(), c.ravel(), ell, model, k)[3].reshape(n, -1)
    Kmat = np.zeros((n, N, N)); Kmat[:, iu, ju] = Kij; Kmat[:, ju, iu] = Kij
    Kii = K_straight_exact(L, ell) if model == "B" else k ** 2 * K_straight_exact(E["r"], ell)
    Kmat[:, np.arange(N), np.arange(N)] = Kii
    return Kmat


def thetas_integral(E, ell, k=1.4, model="B"):
    Kmat = kmat_integral(E, ell, k, model)
    ev, evec = np.linalg.eigh(Kmat)
    mn = float(ev.min())
    ev = np.maximum(ev, 0)
    return np.einsum("nij,nj->ni", evec * np.sqrt(ev)[:, None, :], E["xi"]), mn


def power_delta(theta, a, sigma, dL0_km, c_phi=C_PHI):
    """средняя по конфигурациям мощность E[eta] с независимой частью магистрали delta*L0*dT_i' (13) статьи после усреднения по ней в
    замкнутом виде: sum w^2 + e^{-B} (|sum w e^{j phi}|^2 - sum w^2), B = (c sigma dL0)^2. a = None – равные амплитуды.
    theta (n,N) – реализации интеграла от поля при sigma_T = 1 К (км*К)."""
    n, N = theta.shape
    w = np.full((n, N), 1.0 / N) if a is None else a / a.sum(axis=1, keepdims=True)
    s = (w * np.exp(1j * c_phi * sigma * theta)).sum(axis=1)
    p = s.real ** 2 + s.imag ** 2
    w2 = (w ** 2).sum(axis=1)
    B = (c_phi * sigma * dL0_km) ** 2
    return float(np.mean(w2 + math.exp(-B) * (p - w2)))


def sigma_star_delta(theta, a, dL0_km, G0=1.0, c_phi=C_PHI):
    g = lambda ls: -10 * math.log10(power_delta(theta, a, math.exp(ls), dL0_km, c_phi)) - G0
    return math.exp(brentq(g, math.log(1e-6), math.log(30.0), xtol=1e-11, rtol=1e-12))


def beta_point(N, kappa, eps, G0=1.0, n=64):
    """beta(N, kappa, eps) = c k R sigma* = sqrt(2 A*), точечная модель (quad.J), с множителем e^{-2 A eps^2} (13) статьи; kappa=inf допустимо"""
    target = 10 ** (-G0 / 10)
    Jf = (lambda A: quad.J_kappa_inf(A)) if not np.isfinite(kappa) else (lambda A: quad.J(A, kappa, n))
    f = lambda lnA: 1.0 / N + (N - 1) / N * Jf(math.exp(lnA)) * math.exp(-2 * math.exp(lnA) * eps ** 2) - target
    A = math.exp(brentq(f, math.log(1e-6), math.log(1e4), xtol=1e-11))
    return math.sqrt(2 * A)


def eta_det(phi, a=None):
    """мгновенная мощность при детерминированных фазах phi (n,N): |sum w e^{j phi}|^2"""
    n, N = phi.shape
    w = np.full((n, N), 1.0 / N) if a is None else a / a.sum(axis=1, keepdims=True)
    s = (w * np.exp(1j * phi)).sum(axis=1)
    return s.real ** 2 + s.imag ** 2


# ================================================================ матрицы Q_ij, сценарии магистрали, статистики по конфигурациям
def qmat_from_K(K):
    """Q_ij = K_ii + K_jj - 2 K_ij, K (n,N,N), км^2"""
    d = np.einsum("nii->ni", K)
    return d[:, :, None] + d[:, None, :] - 2 * K


def pair_weights(a):
    """W_ij = w_i w_j, w = a / sum a;  a = None -> равные (нужен N, поэтому a задаётся массивом (n,N))"""
    w = a / a.sum(axis=1, keepdims=True)
    return w[:, :, None] * w[:, None, :]


def prep_scenario(Q, W, dL0_km=0.0, sigma_f=0.0, L0_km=0.0):
    """Q, W -> (Q', W') с независимой частью магистральных волокон (i != j):
    delta: Q'_ij = Q_ij + 2 (delta L0)^2 – растёт с sigma_T (13) статьи, B = (c sigma dL0)^2;
    sigma_f (К, фиксированное, не зависит от tau): W'_ij = W_ij exp(-(c L0 sigma_f)^2) – независимая фаза c L0 sigma_f xi_i.
    Оба способа усредняют по независимым частям в замкнутом виде."""
    N = Q.shape[1]
    off = 1.0 - np.eye(N)
    Q2 = Q + 2 * dL0_km ** 2 * off[None]
    W2 = W * (1.0 + (math.exp(-(C_PHI * L0_km * sigma_f) ** 2) - 1.0) * off[None]) if sigma_f > 0 else W
    return Q2, W2


def loss_cfg(Q, W, s):
    """потеря конфигураций (дБ) по мощности, усреднённой по полю, при sigma_T = s (К)"""
    return -10 * np.log10(np.einsum("nij,nij->n", W, np.exp(-0.5 * (C_PHI * s) ** 2 * Q)))


def _solve_log(f, lo=1e-7, hi=30.0):
    return math.exp(brentq(lambda ls: f(math.exp(ls)), math.log(lo), math.log(hi), xtol=1e-9, rtol=1e-10))


def conf_stats(Q, W, idx=None, G0=1.0, ps=(95,), floor_ok=True):
    """sigma* по средней мощности, tau_p по p-му процентилю потери по конфигурациям, доля > G0 при sigma*.
    Если порог G0 не достигается даже при sigma -> 0 (пол потери от независимой части) – возвращает nan и floor_dB."""
    if idx is not None:
        Q, W = Q[idx], W[idx]
    tau_of = lambda s: 2 * s / V_ETSI
    out = {}
    floor = float(-10 * math.log10(np.einsum("nij,nij->n", W, np.exp(-0.5 * (C_PHI * 1e-7) ** 2 * Q)).mean()))
    out["floor_dB"] = floor
    if floor >= G0:
        out["tau_power_s"] = float("nan"); out["sigma_power_mK"] = float("nan")
        for p in ps: out[f"tau_p{p}_s"] = float("nan"); out[f"gamma_{p}"] = float("nan")
        out["frac_over"] = float("nan")
        return out
    sp = _solve_log(lambda s: -10 * math.log10(float(np.einsum("nij,nij->n", W, np.exp(-0.5 * (C_PHI * s) ** 2 * Q)).mean())) - G0)
    out["sigma_power_mK"] = sp * 1e3; out["tau_power_s"] = tau_of(sp)
    for p in ps:
        try:
            s = _solve_log(lambda s: float(np.percentile(loss_cfg(Q, W, s), p)) - G0)
            out[f"tau_p{p}_s"] = tau_of(s); out[f"gamma_{p}"] = s / sp
        except ValueError:
            out[f"tau_p{p}_s"] = float("nan"); out[f"gamma_{p}"] = float("nan")
    L = loss_cfg(Q, W, sp)
    out["frac_over"] = float(np.mean(L > G0)); out["p05"] = float(np.percentile(L, 5)); out["p95"] = float(np.percentile(L, 95))
    return out


def conf_stats_boot(Q, W, nboot=16, seed=5, ps=(95,), keys=("tau_power_s", "tau_p95_s", "gamma_95", "frac_over")):
    r = conf_stats(Q, W, ps=ps)
    r["n"] = int(Q.shape[0])
    if math.isnan(r["tau_power_s"]):
        return r
    n = Q.shape[0]; rng = np.random.default_rng(seed)
    bs = [conf_stats(Q, W, rng.integers(0, n, n), ps=ps) for _ in range(nboot)]
    for key in keys:
        r[key + "_sd"] = float(np.nanstd([b[key] for b in bs], ddof=1))
    return r


def K_corridor_offset(L0_km, d_km, ell, n=4000):
    """K_c(d)/sigma_T^2 = int_0^L0 int_0^L0 exp(-sqrt((x-y)^2 + d^2)/l) dx dy = 2 int_0^L0 (L0 - u) exp(-sqrt(u^2+d^2)/l) du  (две параллельные прямые на расстоянии d)"""
    from scipy.integrate import quad
    f = lambda u: 2 * (L0_km - u) * math.exp(-math.sqrt(u * u + d_km * d_km) / ell)
    pts = [min(L0_km, ell * m) for m in (0.05, 0.2, 1, 3, 10)]
    return quad(f, 0, L0_km, points=[p for p in pts if 0 < p < L0_km], limit=200, epsabs=1e-12, epsrel=1e-12)[0]


def Q_corridor_offset(L0_km, d_km, ell):
    """вклад общего коридора в Q_ij при боковом разносе d: 2 (K_c(0) - K_c(d)); при d = 0 равен нулю"""
    return 2 * (K_corridor_offset(L0_km, 0.0, ell) - K_corridor_offset(L0_km, d_km, ell))


def Q_fan(E, L0_km, ell, k=1.4):
    """Q_ij (n,N,N, км^2) для архитектуры «веер»: прямые трассы от центрального блока C = (-L0, 0) к узлам k*(x, y)
    (геометрия модели B, расстояния в k раз больше хорды); трассы – лучи из точки C, I_rays + точные K_ii."""
    N, n = E["N"], E["n"]
    X = k * E["x"] + L0_km; Y = k * E["y"]
    Ln = np.hypot(X, Y)
    iu, ju = np.triu_indices(N, 1)
    c = (X[:, iu] * X[:, ju] + Y[:, iu] * Y[:, ju]) / (Ln[:, iu] * Ln[:, ju])
    Kij = I_rays_chunked(Ln[:, iu].ravel(), Ln[:, ju].ravel(), np.clip(c, -1, 1).ravel(), ell).reshape(n, -1)
    Kmat = np.zeros((n, N, N)); Kmat[:, iu, ju] = Kij; Kmat[:, ju, iu] = Kij
    Kmat[:, np.arange(N), np.arange(N)] = K_straight_exact(Ln, ell)
    return qmat_from_K(Kmat)
