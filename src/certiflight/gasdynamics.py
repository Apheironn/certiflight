"""Relations for a calorically perfect gas, used by the reference formulas of the compressible-flow templates."""

from __future__ import annotations

import math
from collections.abc import Callable


def t_ratio(M: float, g: float = 1.4) -> float:
    """Stagnation over static temperature."""
    return 1 + (g - 1) / 2 * M**2


def p_ratio(M: float, g: float = 1.4) -> float:
    return t_ratio(M, g) ** (g / (g - 1))


def area_ratio(M: float, g: float = 1.4) -> float:
    """A / A*."""
    return (2 / (g + 1) * t_ratio(M, g)) ** ((g + 1) / (2 * (g - 1))) / M


def choked_flux(g: float = 1.4) -> float:
    """Mass flow * sqrt(R Tt) / (pt A*)."""
    return math.sqrt(g) * (2 / (g + 1)) ** ((g + 1) / (2 * (g - 1)))


def shock_p(M: float, g: float = 1.4) -> float:
    return 1 + 2 * g / (g + 1) * (M**2 - 1)


def shock_rho(M: float, g: float = 1.4) -> float:
    return (g + 1) * M**2 / ((g - 1) * M**2 + 2)


def shock_t(M: float, g: float = 1.4) -> float:
    return shock_p(M, g) / shock_rho(M, g)


def shock_m2(M: float, g: float = 1.4) -> float:
    return math.sqrt(t_ratio(M, g) / (g * M**2 - (g - 1) / 2))


def shock_pt(M: float, g: float = 1.4) -> float:
    """Stagnation pressure behind over in front of a normal shock."""
    return shock_p(M, g) * p_ratio(shock_m2(M, g), g) / p_ratio(M, g)


def deflection(M: float, beta: float, g: float = 1.4) -> float:
    """Flow deflection of an oblique shock with wave angle beta [rad]."""
    s = M**2 * math.sin(beta) ** 2 - 1
    return math.atan(2 / math.tan(beta) * s / (M**2 * (g + math.cos(2 * beta)) + 2))


def prandtl_meyer(M: float, g: float = 1.4) -> float:
    k = math.sqrt((g + 1) / (g - 1))
    b = math.sqrt(M**2 - 1)
    return k * math.atan(b / k) - math.atan(b)


def solve(f: Callable[[float], float], target: float, lo: float, hi: float) -> float:
    """x with f(x) = target for a rising f."""
    if not f(lo) <= target <= f(hi):
        raise ValueError("no solution in range")
    for _ in range(80):
        mid = (lo + hi) / 2
        lo, hi = (mid, hi) if f(mid) < target else (lo, mid)
    return (lo + hi) / 2
