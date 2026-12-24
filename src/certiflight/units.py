"""Shared unit registry, constants and number formatting.

Every quantity in Certiflight goes through this single pint registry so that the
generator and the verifier always agree on unit definitions.
"""

from __future__ import annotations

import math

import pint

ureg = pint.UnitRegistry(autoconvert_offset_to_baseunit=True)
Q_ = ureg.Quantity

# Standard gravity (exact, ISO 80000-3).
G0 = Q_(9.80665, "m/s**2")

# How unit strings are shown to the model. Keys are pint-parsable strings.
DISPLAY: dict[str, str] = {
    "m**2": "m²",
    "ft**2": "ft²",
    "kg/m**3": "kg/m³",
    "slug/ft**3": "slug/ft³",
    "lbf/ft**2": "lbf/ft²",
    "inch": "in",
    "lbf/inch": "lbf/in",
    "kg/(N*s)": "kg/(N·s)",
    "mg/(N*s)": "mg/(N·s)",
    "lb/(lbf*h)": "lb/(lbf·h)",
    "kg/(kW*h)": "kg/(kW·h)",
    "lb/(hp*h)": "lb/(hp·h)",
    "Pa*s": "Pa·s",
    "dimensionless": "",
    # version 2 topics
    "m**3": "m³", "cm**2": "cm²", "mm**2": "mm²", "cm**4": "cm⁴", "m**2/s": "m²/s", "m/s**2": "m/s²", "km**3/s**2": "km³/s²",
    "N*m": "N·m", "kN*m": "kN·m", "N*s/m": "N·s/m", "W/(m*K)": "W/(m·K)", "kW/m**2": "kW/m²",
}


def display_unit(unit: str) -> str:
    return DISPLAY.get(unit, unit)


def render_quantity(text_value: str, unit: str) -> str:
    """Render an already formatted number with its unit, as shown in a question."""
    if unit == "dimensionless":
        return text_value
    if unit == "deg":
        return f"{text_value}°"
    return f"{text_value} {display_unit(unit)}"


def fmt_sig(x: float, sig: int) -> str:
    """Format x with `sig` significant figures, without trailing zeros.

    Plain decimal notation for 1e-3 <= |x| < 1e7, otherwise compact
    scientific notation such as ``2.32e-5``. The returned string always
    round-trips through ``float()``.
    """
    if x == 0 or not math.isfinite(x):
        return "0" if x == 0 else str(x)
    ax = abs(x)
    if ax < 1e-3 or ax >= 1e7:
        mant, exp = f"{x:.{sig - 1}e}".split("e")
        if "." in mant:
            mant = mant.rstrip("0").rstrip(".")
        return f"{mant}e{int(exp)}"
    decimals = sig - 1 - math.floor(math.log10(ax))
    r = round(x, decimals)
    if decimals <= 0:
        return str(int(r))
    s = f"{r:.{decimals}f}"
    if "." in s:
        s = s.rstrip("0").rstrip(".")
    return s
