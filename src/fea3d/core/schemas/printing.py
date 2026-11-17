"""Print settings resolved from the slicer, and the part's orientation on the bed."""

from typing import Annotated

from pydantic import Field

from fea3d.core.schemas.base import Name, Schema
from fea3d.core.units import Angle, Fraction, PositiveLength, PositiveVelocity, Temperature

Count = Annotated[int, Field(ge=0)]


class PrintSettings(Schema):
    layer_height: PositiveLength
    line_width: PositiveLength
    wall_loops: Count
    top_layers: Count
    bottom_layers: Count
    infill_pattern: Name
    infill_density: Fraction
    nozzle_temperature: Temperature
    bed_temperature: Temperature
    fan_speed: Fraction
    print_speed: PositiveVelocity


class Orientation(Schema):
    """Rotation of the part on the bed: about X, then Y, then Z (fixed axes)."""

    rx: Angle = 0.0
    ry: Angle = 0.0
    rz: Angle = 0.0
