# -*- coding: utf-8 -*-
"""Контроль ядра core_integral: g(x) и одноярусная схема (3,20 / 7,65 / 8,42 мК). Секунды."""
import _bootstrap  # noqa: F401
from core_integral import *
g = [float(g_func(x)) for x in (0.14 / 0.5, 0.14 / 0.1, 5 / 0.5, 7 / 0.5)]
print("g", [round(v, 3) for v in g])
R, ell = 5.0, 0.5
sp = PairQuad(R, ell, 1.4, "B", 20, 20, kind="point").sigma_star(8) * 1e3
q = PairQuad(R, ell, 1.4, "B", 20, 20)
si, s0, sf = q.sigma_star(8) * 1e3, q.sigma_star(8, which="indep") * 1e3, q.sigma_star(8, which="full") * 1e3
print("одноярусная мК: точечная %.3f, K=0 %.3f, интегр. %.3f, полная корр. %.2f" % (sp, s0, si, sf))
ok = [abs(g[0] - 0.913) < 2e-3, abs(g[1] - 0.660) < 2e-3, abs(g[2] - 0.180) < 2e-3, abs(g[3] - 0.133) < 2e-3, abs(sp - 3.20) < 0.01, abs(s0 - 7.65) < 0.02, abs(si - 8.42) < 0.02]
print("OK" if all(ok) else "РАСХОЖДЕНИЕ", ok)
