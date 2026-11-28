"""Load cases: loads, supports and bolts applied to faces of the part's surface mesh.

Faces are triangle indices of the part's surface mesh, as picked in the 3D view. A
project may have several load cases (pedido 26); each is solved on the same mesh.
"""

from typing import Annotated, Literal, Self

from pydantic import Field, model_validator

from fea3d.core.schemas.base import FaceIds, Name, Schema, require_unique
from fea3d.core.units import Force, Length, Stress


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
    """The displacements of the faces along the held axes are zero (all three: clamped).

    ``axes`` says which of Ux, Uy, Uz are held, in the part's own axes.
    """

    type: Literal["fixed"] = "fixed"
    name: Name
    faces: FaceIds
    axes: tuple[bool, bool, bool] = (True, True, True)

    @model_validator(mode="after")
    def _holds_something(self) -> Self:
        if not any(self.axes):
            raise ValueError(f"the support '{self.name}' holds no axis")
        return self


class SlidingSupport(Schema):
    """Displacement normal to the faces is zero; the faces may slide along themselves."""

    type: Literal["sliding"] = "sliding"
    name: Name
    faces: FaceIds


class Bolt(Schema):
    """A bolt through a hole of the part (pedido 26).

    ``faces`` are the wall of the hole. The bolt is a rigid spider (RBE2): the hole wall
    moves as one rigid body with a node on the bolt axis, where ``force`` (N, part axes)
    acts; with ``holds`` the bolt is fixed instead and holds the part by the hole.
    ``preload`` (N) clamps the part between the head and the nut: it pushes on the faces
    around the hole ends, out to the ``washer`` diameter (the bearing area). Without a
    face at the far end (the bolt goes into a thread), the hole wall takes it back.
    """

    type: Literal["bolt"] = "bolt"
    name: Name
    faces: FaceIds
    force: tuple[Force, Force, Force] = (0.0, 0.0, 0.0)
    preload: Annotated[Force, Field(ge=0)] = 0.0
    washer: Annotated[Length, Field(ge=0)] = Field(
        default=0.0, description="washer or head diameter, mm; 0: twice the hole's"
    )
    holds: bool = False


Load = Annotated[ForceLoad | PressureLoad, Field(discriminator="type")]
Support = Annotated[FixedSupport | SlidingSupport, Field(discriminator="type")]


class LoadCase(Schema):
    name: Name
    supports: tuple[Support, ...] = ()
    loads: tuple[Load, ...] = ()
    bolts: tuple[Bolt, ...] = ()

    @model_validator(mode="after")
    def _unique_names(self) -> Self:
        items = (*self.supports, *self.loads, *self.bolts)
        require_unique([item.name for item in items], "load, support or bolt")
        return self
