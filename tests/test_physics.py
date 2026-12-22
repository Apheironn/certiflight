import math

import pytest

from certiflight.physics import (
    isa_density,
    isa_pressure,
    isa_speed_of_sound,
    isa_temperature,
    sutherland_viscosity,
)
from certiflight.units import Q_, fmt_sig


@pytest.mark.parametrize(
    "h, T, p, rho",
    [
        (0, 288.15, 101_325.0, 1.2250),
        (5_000, 255.65, 54_019.9, 0.73612),
        (11_000, 216.65, 22_632.1, 0.36392),
        (20_000, 216.65, 5_474.9, 0.088035),
    ],
)
def test_isa_reference_values(h, T, p, rho):
    # Reference values from the ICAO standard atmosphere tables.
    assert isa_temperature(Q_(h, "m")).m_as("K") == pytest.approx(T, rel=1e-4)
    assert isa_pressure(Q_(h, "m")).m_as("Pa") == pytest.approx(p, rel=1e-4)
    assert isa_density(Q_(h, "m")).m_as("kg/m**3") == pytest.approx(rho, rel=1e-3)


def test_isa_accepts_feet_and_sea_level_sound_speed():
    assert isa_pressure(Q_(36_089, "ft")).m_as("Pa") == pytest.approx(22_632, rel=1e-3)
    assert isa_speed_of_sound(Q_(0, "m")).m_as("m/s") == pytest.approx(340.294, rel=1e-5)


def test_isa_out_of_range():
    with pytest.raises(ValueError):
        isa_density(Q_(25_000, "m"))


def test_sutherland_sea_level():
    assert sutherland_viscosity(Q_(288.15, "K")).m_as("Pa*s") == pytest.approx(1.7894e-5, rel=1e-3)


@pytest.mark.parametrize(
    "x, sig, expected",
    [
        (1234.567, 3, "1230"),
        (0.012345, 3, "0.0123"),
        (230.0, 3, "230"),
        (9.996, 3, "10"),
        (2.3456e-5, 3, "2.35e-5"),
        (1.5e7, 2, "1.5e7"),
        (0.5, 2, "0.5"),
    ],
)
def test_fmt_sig(x, sig, expected):
    assert fmt_sig(x, sig) == expected
    assert math.isclose(float(fmt_sig(x, sig)), float(expected))
