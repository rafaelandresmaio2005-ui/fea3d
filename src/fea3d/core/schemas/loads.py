"""Load cases: loads and supports applied to faces of the part's surface mesh.

Faces are triangle indices of the part's surface mesh, as picked in the 3D view.
"""

from typing import Annotated, Literal, Self

from pydantic import Field, model_validator

from fea3d.core.schemas.base import FaceIds, Name, Schema, require_unique
from fea3d.core.units import Force, Stress


class ForceLoad(Schema):
    """A total force vector, spread over the faces in proportion to their area."""

    type: Literal["force"] = "force"
    name: Name
    faces: FaceIds
    force: tuple[Force, Force, Force]


class PressureLoad(Schema):
    """A pressure normal to the faces; positive pushes into the part."""

    type: Literal["pressure"] = "pressure"
    name: Name
    faces: FaceIds
    pressure: Stress


class FixedSupport(Schema):
    """All displacements of the faces are zero (clamped)."""

    type: Literal["fixed"] = "fixed"
    name: Name
    faces: FaceIds


class SlidingSupport(Schema):
    """Displacement normal to the faces is zero; the faces may slide along themselves."""

    type: Literal["sliding"] = "sliding"
    name: Name
    faces: FaceIds


Load = Annotated[ForceLoad | PressureLoad, Field(discriminator="type")]
Support = Annotated[FixedSupport | SlidingSupport, Field(discriminator="type")]


class LoadCase(Schema):
    name: Name
    supports: tuple[Support, ...] = ()
    loads: tuple[Load, ...] = ()

    @model_validator(mode="after")
    def _unique_names(self) -> Self:
        require_unique([item.name for item in (*self.supports, *self.loads)], "load or support")
        return self
