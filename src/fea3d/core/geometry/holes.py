"""The hole of a bolt (pedido 26): its axis, radius and ends, and the faces around them.

The wall of a hole is picked as triangles of the part's surface. Their normals all lie
across the axis, so the axis is the direction least present in the normals (smallest
eigenvector of their area-weighted scatter); the axis passes through the point that
best fits the wall as a cylinder (least squares on the projected centres). The head
and the nut press on the flat faces around the two ends of the hole, out to the washer
diameter: those are the bearing faces of the preload.
"""

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
import trimesh


@dataclass(frozen=True)
class Hole:
    centre: np.ndarray  # (3,) a point on the axis, half-way along the hole
    axis: np.ndarray  # (3,) unit
    radius: float  # mm
    length: float  # mm, along the axis, between the ends of the picked wall
    #: Triangles around each end within the washer, facing out of the part along the
    #: axis: ``ends[0]`` at -axis (centre - length/2), ``ends[1]`` at +axis.
    ends: tuple[np.ndarray, np.ndarray]
    #: Area of the bearing faces at each end (mm²).
    bearing_areas: tuple[float, float]

    @property
    def diameter(self) -> float:
        return 2 * self.radius


class HoleError(ValueError):
    pass


def fit_hole(
    surface: trimesh.Trimesh,
    wall: Sequence[int],
    washer: float = 0.0,
    tolerance: float | None = None,
) -> Hole:
    """The hole whose wall is the triangles ``wall`` of ``surface``.

    ``washer`` is the diameter the head and nut press out to (0: twice the hole's).
    """
    wall = np.unique(np.asarray(wall, dtype=np.int64))
    if len(wall) < 3:
        raise HoleError("pick the wall of the hole (at least three triangles)")
    normals = np.asarray(surface.face_normals)[wall]
    areas = np.asarray(surface.area_faces)[wall]
    centres = np.asarray(surface.triangles_center)[wall]
    scatter = (normals * areas[:, None]).T @ normals
    values, vectors = np.linalg.eigh(scatter)
    axis = vectors[:, 0]
    # Around a round hole the normals spread over a plane: two similar eigenvalues and
    # one near zero (the axis).
    if values[1] < 0.2 * values[2] or values[0] > 0.1 * values[2]:
        raise HoleError("the picked faces are not the wall of a round hole")
    # Least squares circle in the plane across the axis.
    u = np.cross(axis, [1.0, 0.0, 0.0])
    if np.linalg.norm(u) < 0.5:
        u = np.cross(axis, [0.0, 1.0, 0.0])
    u /= np.linalg.norm(u)
    v = np.cross(axis, u)
    x, y = centres @ u, centres @ v
    A = np.column_stack([2 * x, 2 * y, np.ones_like(x)])
    (cx, cy, c), *_ = np.linalg.lstsq(A, x**2 + y**2, rcond=None)
    radius = float(np.sqrt(max(c + cx**2 + cy**2, 0.0)))
    # The radius from the centres is a little short of the true one (they are inside the
    # facets of a polygonal hole); take the mean distance of the wall's vertices instead.
    corners = np.asarray(surface.vertices)[np.asarray(surface.faces)[wall]].reshape(-1, 3)
    radial = np.column_stack([corners @ u - cx, corners @ v - cy])
    radius = float(np.mean(np.linalg.norm(radial, axis=1))) or radius
    along = corners @ axis
    low, high = float(along.min()), float(along.max())
    centre = cx * u + cy * v + (low + high) / 2 * axis
    length = high - low
    washer = washer if washer > 0 else 4 * radius
    tolerance = tolerance if tolerance is not None else max(0.05 * radius, 0.05)

    # Bearing faces: flat, facing along the axis (outwards at that end), at the end's
    # height, between the hole and the washer.
    all_centres = np.asarray(surface.triangles_center)
    all_normals = np.asarray(surface.face_normals)
    offset = all_centres - centre
    height = offset @ axis
    distance = np.linalg.norm(offset - np.outer(height, axis), axis=1)
    facing = all_normals @ axis
    near = (distance >= radius * 0.9) & (distance <= washer / 2)
    ends = []
    bearing = []
    for sign in (-1, 1):
        chosen = np.flatnonzero(
            near & (sign * facing > 0.9) & (np.abs(height - sign * length / 2) <= tolerance)
        )
        ends.append(chosen)
        bearing.append(float(np.asarray(surface.area_faces)[chosen].sum()))
    return Hole(centre, axis, radius, length, (ends[0], ends[1]), (bearing[0], bearing[1]))
