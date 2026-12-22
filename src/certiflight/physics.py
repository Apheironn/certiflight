"""Reference physics used by the templates.

International Standard Atmosphere (ISO 2533 / ICAO), troposphere and the
isothermal lower stratosphere, valid for geopotential altitudes -1 km to 20 km.
"""

from __future__ import annotations

import math

from .units import Q_, ureg

T0 = 288.15  # K
P0 = 101_325.0  # Pa
LAPSE = 0.0065  # K/m, troposphere
R_AIR = 287.05287  # J/(kg K)
GAMMA = 1.4
G = 9.80665  # m/s^2
H_TROPOPAUSE = 11_000.0  # m
T_TROPOPAUSE = T0 - LAPSE * H_TROPOPAUSE  # 216.65 K
P_TROPOPAUSE = P0 * (T_TROPOPAUSE / T0) ** (G / (LAPSE * R_AIR))  # ~22632 Pa
H_MAX = 20_000.0


def _isa_si(h_m: float) -> tuple[float, float, float]:
    """Return (T [K], p [Pa], rho [kg/m^3]) at geopotential altitude h_m."""
    if not -1000.0 <= h_m <= H_MAX:
        raise ValueError(f"ISA model valid for -1000..{H_MAX:.0f} m, got {h_m:.1f} m")
    if h_m <= H_TROPOPAUSE:
        T = T0 - LAPSE * h_m
        p = P0 * (T / T0) ** (G / (LAPSE * R_AIR))
    else:
        T = T_TROPOPAUSE
        p = P_TROPOPAUSE * math.exp(-G * (h_m - H_TROPOPAUSE) / (R_AIR * T))
    return T, p, p / (R_AIR * T)


def _h(h) -> float:
    return h.m_as("m") if hasattr(h, "m_as") else float(h)


def isa_temperature(h):
    return Q_(_isa_si(_h(h))[0], "K")


def isa_pressure(h):
    return Q_(_isa_si(_h(h))[1], "Pa")


def isa_density(h):
    return Q_(_isa_si(_h(h))[2], "kg/m**3")


def speed_of_sound(T):
    T_k = T.m_as("K") if hasattr(T, "m_as") else float(T)
    return Q_(math.sqrt(GAMMA * R_AIR * T_k), "m/s")


def isa_speed_of_sound(h):
    return speed_of_sound(isa_temperature(h))


def sutherland_viscosity(T):
    """Dynamic viscosity of air, mu = 1.458e-6 T^1.5 / (T + 110.4) Pa s."""
    T_k = T.m_as("K") if hasattr(T, "m_as") else float(T)
    return Q_(1.458e-6 * T_k**1.5 / (T_k + 110.4), "Pa*s")


# Small helpers so template formulas read like textbook equations.
def ln(x) -> float:
    """Natural log of a dimensionless quantity (or plain number)."""
    return math.log(x.m_as("dimensionless") if hasattr(x, "m_as") else x)


def tan(angle) -> float:
    return math.tan(angle.m_as("rad"))


def cos(angle) -> float:
    return math.cos(angle.m_as("rad"))


def sqrt(q):
    return q**0.5


PI = math.pi
DIMLESS = ureg.dimensionless
