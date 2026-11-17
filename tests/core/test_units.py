"""Internal unit system: conversions in, formatting out, and refusal of wrong units."""

import math

import pytest
from pydantic import BaseModel, ValidationError

from fea3d.core import units
from fea3d.core.units import (
    ANGLE,
    DENSITY,
    FORCE,
    FRACTION,
    LENGTH,
    STRESS,
    TEMPERATURE,
    VELOCITY,
    Angle,
    Fraction,
    PositiveStress,
    Temperature,
    celsius_to_kelvin,
    format_internal,
    to_internal,
    ureg,
)


def test_internal_system_is_coherent():
    # Newton's law and stress = force / area hold with no conversion factors.
    assert ureg.Quantity(1, "t * mm / s^2").to("N").magnitude == pytest.approx(1)
    assert ureg.Quantity(1, "MPa * mm^2").to("N").magnitude == pytest.approx(1)
    assert ureg.Quantity(1, "N * mm").to("t * mm^2 / s^2").magnitude == pytest.approx(1)


@pytest.mark.parametrize(
    ("text", "kind", "expected"),
    [
        ("3.5 GPa", STRESS, 3500),
        ("200 kPa", STRESS, 0.2),
        ("1 N/mm^2", STRESS, 1),
        ("0.2 kN", FORCE, 200),
        ("1 lbf", FORCE, 4.4482216152605),
        ("1 in", LENGTH, 25.4),
        ("2 cm", LENGTH, 20),
        ("1.24 g/cm^3", DENSITY, 1.24e-9),
        ("1240 kg/m^3", DENSITY, 1.24e-9),
        ("0.2 m/s", VELOCITY, 200),
        ("473.15 K", TEMPERATURE, 200),
        ("220 °C", TEMPERATURE, 220),
        ("220 degC", TEMPERATURE, 220),
        ("68 degF", TEMPERATURE, 20),
        ("90 deg", ANGLE, 90),
        (f"{math.pi} rad", ANGLE, 180),
        ("20 %", FRACTION, 0.2),
        ("0.2", FRACTION, 0.2),
        ("-1.5e3 MPa", STRESS, -1500),
        (".5 mm", LENGTH, 0.5),
    ],
)
def test_converts_to_internal_units(text, kind, expected):
    assert to_internal(text, kind, require_unit=True) == pytest.approx(expected, rel=1e-12)


@pytest.mark.parametrize(
    ("text", "kind", "message"),
    [
        ("10 N", STRESS, "is not a stress"),
        ("10 MPa", LENGTH, "is not a length"),
        ("1 kg", FORCE, "is not a force"),
        ("90 deg", FRACTION, "not accepted"),
        ("20 %", ANGLE, "not accepted"),
        ("1 mm", FRACTION, "is not a fraction"),
        ("3 foo", STRESS, "unknown unit"),
        ("3 MPa)", STRESS, "unknown unit"),
        ("MPa", STRESS, "cannot read"),
        ("three MPa", STRESS, "cannot read"),
        ("", STRESS, "cannot read"),
        ("3500", STRESS, "missing unit"),
        ("nan MPa", STRESS, "cannot read"),
        ("1e999 MPa", STRESS, "finite"),
    ],
)
def test_refuses_wrong_units(text, kind, message):
    with pytest.raises(ValueError, match=message):
        to_internal(text, kind, require_unit=True)


@pytest.mark.parametrize("value", [True, None, [1, 2], {"value": 1}])
def test_refuses_non_numbers(value):
    with pytest.raises(ValueError, match="expected a stress"):
        to_internal(value, STRESS)


def test_bare_numbers_are_internal_units_unless_units_are_required():
    assert to_internal(3500, STRESS) == 3500
    assert to_internal("3500", STRESS) == 3500
    with pytest.raises(ValueError, match="missing unit"):
        to_internal(3500, STRESS, require_unit=True)
    # Ratios never need a unit.
    assert to_internal(0.25, FRACTION, require_unit=True) == 0.25


@pytest.mark.parametrize(
    ("value", "kind", "expected"),
    [
        (3500.0, STRESS, "3500 MPa"),
        (0.42, LENGTH, "0.42 mm"),
        (-200.0, FORCE, "-200 N"),
        (1.24e-9, DENSITY, "1.24e-09 t/mm^3"),
        (220.0, TEMPERATURE, "220 °C"),
        (0.2, FRACTION, 0.2),
    ],
)
def test_format_internal(value, kind, expected):
    assert format_internal(value, kind) == expected


@pytest.mark.parametrize("value", [0.1, 1 / 3, 1e-12, 123456.789, 2.5e20, -0.0, 7.0])
@pytest.mark.parametrize("kind", [STRESS, LENGTH, DENSITY, TEMPERATURE])
def test_format_reads_back_to_the_same_float(value, kind):
    assert to_internal(format_internal(value, kind), kind, require_unit=True) == value


def test_celsius_to_kelvin():
    assert celsius_to_kelvin(0) == pytest.approx(273.15)
    assert celsius_to_kelvin(units.ABSOLUTE_ZERO_C) == 0


class _Fields(BaseModel):
    modulus: PositiveStress
    temperature: Temperature
    density: Fraction
    angle: Angle


_VALID = {"modulus": "3 GPa", "temperature": "20 °C", "density": "15 %", "angle": "0 deg"}


def test_field_types_validate_and_serialize():
    fields = _Fields.model_validate(_VALID, context={units.REQUIRE_UNITS: True})
    assert fields.model_dump() == {
        "modulus": 3000,
        "temperature": 20,
        "density": 0.15,
        "angle": 0,
    }
    assert fields.model_dump(mode="json") == {
        "modulus": "3000 MPa",
        "temperature": "20 °C",
        "density": 0.15,
        "angle": "0 deg",
    }


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("modulus", "-3 GPa"),
        ("modulus", "0 MPa"),
        ("modulus", "3 GN"),
        ("temperature", "-300 °C"),
        ("temperature", "-1 K"),
        ("density", "120 %"),
        ("density", "-0.1"),
        ("angle", "45"),
    ],
)
def test_field_types_refuse_bad_values(field, value):
    with pytest.raises(ValidationError):
        _Fields.model_validate({**_VALID, field: value}, context={units.REQUIRE_UNITS: True})


def test_python_code_passes_internal_floats():
    fields = _Fields(modulus=3000, temperature=20, density=0.15, angle=0)
    assert fields.modulus == 3000
