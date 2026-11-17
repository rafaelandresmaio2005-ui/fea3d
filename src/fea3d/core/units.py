"""Internal unit system and unit-aware pydantic field types.

Inside FEA3D every physical value is a plain ``float`` in one coherent system:

========== ==================
length     mm
force      N
stress     MPa (= N/mm^2)
time       s
mass       t (tonne), so that N = t*mm/s^2
density    t/mm^3
========== ==================

Temperatures are stored in degrees Celsius and converted to kelvin only inside
thermal calculations (:func:`celsius_to_kelvin`). Angles are stored in degrees.

pint is used only at the edges: to read strings such as ``"3.5 GPa"`` from YAML
files or the UI, and to write values back out. Values read from files must carry
a unit (see :data:`REQUIRE_UNITS`); a wrong or unknown unit is refused.
"""

import math
import re
from collections.abc import Callable
from dataclasses import dataclass
from typing import Annotated, Any

import pint
from annotated_types import Ge, Gt, Le
from pydantic import BeforeValidator, PlainSerializer, ValidationInfo, WithJsonSchema

ureg = pint.UnitRegistry()

#: Validation-context key. When true, dimensional values given as bare numbers are
#: refused instead of being taken as internal units. Set when reading files.
REQUIRE_UNITS = "require_units"

ABSOLUTE_ZERO_C = -273.15


@dataclass(frozen=True)
class Kind:
    """A physical quantity kind and the unit it is stored in."""

    name: str
    unit: str
    #: For dimensionless kinds (pint treats degrees and percent as dimensionless),
    #: the pint unit names accepted, so that "90 deg" is not read as a fraction.
    allowed_units: frozenset[str] | None = None
    #: False for ratios, which may always be written as bare numbers.
    unit_required: bool = True


LENGTH = Kind("length", "mm")
FORCE = Kind("force", "N")
STRESS = Kind("stress", "MPa")
TIME = Kind("time", "s")
MASS = Kind("mass", "t")
DENSITY = Kind("density", "t/mm^3")
VELOCITY = Kind("velocity", "mm/s")
TEMPERATURE = Kind("temperature", "°C")
ANGLE = Kind("angle", "deg", allowed_units=frozenset({"degree", "radian"}))
FRACTION = Kind(
    "fraction", "", allowed_units=frozenset({"dimensionless", "percent"}), unit_required=False
)

_NUMBER_AND_UNIT = re.compile(r"^\s*([+-]?(?:\d+\.?\d*|\.\d+)(?:[eE][+-]?\d+)?)\s*(.*?)\s*$")
_PINT_PARSE_ERRORS = (pint.PintError, ValueError, TypeError, SyntaxError, AttributeError)


def _example(kind: Kind) -> str:
    return f"'10 {kind.unit}'" if kind.unit else "'0.5' or '50 %'"


def to_internal(value: Any, kind: Kind, *, require_unit: bool = False) -> float:
    """Convert ``value`` (a number or a string such as ``"3.5 GPa"``) to internal units.

    Bare numbers are taken as already being in internal units, unless
    ``require_unit`` is true and the kind needs a unit.
    """
    if isinstance(value, bool) or not isinstance(value, int | float | str):
        raise ValueError(f"expected a {kind.name} such as {_example(kind)}, got {value!r}")

    if isinstance(value, str):
        match = _NUMBER_AND_UNIT.match(value)
        if match is None:
            raise ValueError(
                f"cannot read {value!r} as a {kind.name}: "
                f"write a number followed by a unit, such as {_example(kind)}"
            )
        number, unit = float(match[1]), match[2]
    else:
        number, unit = float(value), ""

    if not math.isfinite(number):
        raise ValueError(f"{kind.name} must be a finite number, got {value!r}")

    if not unit:
        if require_unit and kind.unit_required:
            raise ValueError(
                f"missing unit in {value!r}: write the {kind.name} with a unit, "
                f"such as '{number:g} {kind.unit}'"
            )
        return number

    return _convert(number, unit, kind, value)


def _convert(number: float, unit: str, kind: Kind, original: Any) -> float:
    try:
        quantity = ureg.Quantity(number, unit)
    except _PINT_PARSE_ERRORS:
        raise ValueError(f"unknown unit {unit!r} in {original!r}") from None

    target = kind.unit or "dimensionless"
    if kind.allowed_units is not None and str(quantity.units) not in kind.allowed_units:
        raise ValueError(
            f"{original!r} is not a {kind.name}: unit {unit!r} is not accepted here "
            f"(use {_example(kind)})"
        )
    try:
        converted = float(quantity.to(target).magnitude)
    except pint.DimensionalityError:
        raise ValueError(
            f"{original!r} is not a {kind.name}: {unit!r} has dimensions "
            f"{quantity.dimensionality}, a {kind.name} is measured in {target}"
        ) from None
    if not math.isfinite(converted):
        raise ValueError(f"{kind.name} must be a finite number, got {original!r}")
    return converted


def format_internal(value: float, kind: Kind) -> str | float:
    """Write an internal value for a file: ``"3500 MPa"``; ratios stay bare numbers.

    Uses the shortest text that reads back to exactly the same float.
    """
    if not kind.unit:
        return value
    text = str(int(value)) if value.is_integer() and abs(value) < 1e15 else repr(value)
    return f"{text} {kind.unit}"


def celsius_to_kelvin(temperature_c: float) -> float:
    """Convert a stored temperature (degrees Celsius) to kelvin for thermal calculations."""
    return temperature_c - ABSOLUTE_ZERO_C


def _validator(kind: Kind) -> Callable[[Any, ValidationInfo], float]:
    def validate(value: Any, info: ValidationInfo) -> float:
        require = bool(info.context and info.context.get(REQUIRE_UNITS))
        return to_internal(value, kind, require_unit=require)

    return validate


def _quantity(kind: Kind) -> Any:
    description = f"{kind.name} in {kind.unit}" if kind.unit else f"{kind.name} (0 to 1, or %)"
    return Annotated[
        float,
        BeforeValidator(_validator(kind)),
        PlainSerializer(lambda v: format_internal(v, kind), when_used="json"),
        WithJsonSchema({"type": "string" if kind.unit else "number", "description": description}),
    ]


# Field types for pydantic schemas. Python code passes floats in internal units;
# files and the UI may use any unit of the right kind.
Length = _quantity(LENGTH)
Force = _quantity(FORCE)
Stress = _quantity(STRESS)
Time = _quantity(TIME)
Mass = _quantity(MASS)
Density = _quantity(DENSITY)
Velocity = _quantity(VELOCITY)
Temperature = Annotated[_quantity(TEMPERATURE), Gt(ABSOLUTE_ZERO_C)]
Angle = _quantity(ANGLE)
Fraction = Annotated[_quantity(FRACTION), Ge(0), Le(1)]

PositiveLength = Annotated[Length, Gt(0)]
NonNegativeLength = Annotated[Length, Ge(0)]
PositiveStress = Annotated[Stress, Gt(0)]
NonNegativeStress = Annotated[Stress, Ge(0)]
PositiveDensity = Annotated[Density, Gt(0)]
PositiveVelocity = Annotated[Velocity, Gt(0)]
