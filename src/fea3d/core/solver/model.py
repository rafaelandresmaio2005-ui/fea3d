"""From the part to the solver: element stiffness, faces and load cases.

- :func:`element_stiffness` gives every element its material, from its region and turned
  to its axes (:class:`~fea3d.core.geometry.tetmesh.TetMesh`): walls and thin solid
  elements the bead itself; solid elements spanning layers in both directions the average
  of the bead at 0 and 90 degrees (cross-ply); infill the table of its pattern (pedido 12),
  whose x axis is the infill direction, the element's axis 1.
- :func:`facets_for_faces` finds the boundary facets of the tetrahedral mesh that lie on
  faces picked on the part's surface (triangles of the original mesh, as in the load
  cases): a facet belongs to a face when the surface triangle nearest to its centre is one
  of the picked ones, it is that close to it, and both face the same way.
- :func:`boundaries_for_load_case` turns a project's load case into solver conditions.
"""

from collections.abc import Sequence

import numpy as np
import trimesh
from skfem import MeshTet

from fea3d.core.geometry.tetmesh import TetMesh
from fea3d.core.materials.elasticity import in_plane_average, rotate_stiffness
from fea3d.core.schemas.loads import LoadCase
from fea3d.core.solver.static import Boundary, SolverError, facet_normals

#: A facet farther than this from the picked face (relative to the part's size) is not on
#: it; fTetWild keeps the surface within 1e-3 of the diagonal.
FACE_TOLERANCE = 3e-3
#: Largest angle between a facet and the picked face it belongs to.
FACE_ANGLE_DEG = 45.0


def skfem_mesh(tetmesh: TetMesh) -> MeshTet:
    return MeshTet(np.ascontiguousarray(tetmesh.nodes.T), np.ascontiguousarray(tetmesh.tets.T))


def element_stiffness(
    tetmesh: TetMesh, bead_stiffness: np.ndarray, infill_stiffness: np.ndarray
) -> np.ndarray:
    """(M, 6, 6) global stiffness of each element.

    ``bead_stiffness`` is the material in bead axes; ``infill_stiffness`` the infill's
    effective stiffness in pattern axes (x = infill direction), e.g. ``table(density)``.

    An element that mixes regions (a wall band thinner than the element, the edge of a
    top shell) gets the average of the stiffness of each region, turned to that region's
    own axes and weighted by its share of the element (Voigt: the regions strain
    together, exact along the band, stiffer than the band across it).
    """
    return sum(
        fraction[:, None, None] * C
        for fraction, C in zip(
            region_fractions(tetmesh).T,
            region_stiffness(tetmesh, bead_stiffness, infill_stiffness),
            strict=True,
        )
    )


def region_fractions(tetmesh: TetMesh) -> np.ndarray:
    """(M, 3) share of WALL, SOLID, INFILL used for the stiffness: the sampled fractions,
    or the element's region alone when the mesh has no region axes."""
    if tetmesh.region_axes is None:
        return np.stack([tetmesh.regions == r for r in (1, 2, 3)], axis=1).astype(float)
    fractions = np.asarray(tetmesh.fractions, dtype=float)
    return fractions / np.maximum(fractions.sum(axis=1, keepdims=True), 1e-12)


def region_stiffness(
    tetmesh: TetMesh, bead_stiffness: np.ndarray, infill_stiffness: np.ndarray
) -> list[np.ndarray]:
    """[(M, 6, 6)] * 3: the global stiffness each region (WALL, SOLID, INFILL) would give
    each element, in its own axes."""
    bead = np.asarray(bead_stiffness, dtype=float)
    infill = np.asarray(infill_stiffness, dtype=float)
    cross = in_plane_average(bead, angles=(0, 90))
    n = len(tetmesh)
    if tetmesh.region_axes is None:
        axes = np.broadcast_to(tetmesh.axes[:, None], (n, 3, 3, 3))
        tall = np.asarray(tetmesh.cross_ply, dtype=bool)
    else:
        axes = tetmesh.region_axes
        tall = np.asarray(tetmesh.tall, dtype=bool)
    solid = np.empty((n, 6, 6))
    solid[:] = bead
    solid[tall] = cross
    return [
        rotate_stiffness(np.broadcast_to(bead, (n, 6, 6)).copy(), np.ascontiguousarray(axes[:, 0])),
        rotate_stiffness(solid, np.ascontiguousarray(axes[:, 1])),
        rotate_stiffness(
            np.broadcast_to(infill, (n, 6, 6)).copy(), np.ascontiguousarray(axes[:, 2])
        ),
    ]


def facets_for_faces(
    mesh: MeshTet,
    surface: trimesh.Trimesh,
    triangles: Sequence[int],
    tolerance: float | None = None,
) -> np.ndarray:
    """Boundary facets of ``mesh`` on the ``triangles`` of the part's ``surface``."""
    import pyvista as pv

    triangles = np.asarray(triangles, dtype=np.int64)
    if len(triangles) and (triangles.min() < 0 or triangles.max() >= len(surface.faces)):
        raise SolverError(f"face ids must be below {len(surface.faces)}")
    if tolerance is None:
        tolerance = FACE_TOLERANCE * float(np.linalg.norm(np.ptp(surface.vertices, axis=0)))
    boundary = mesh.boundary_facets()
    normal, _ = facet_normals(mesh, boundary)
    centres = mesh.p[:, mesh.facets[:, boundary]].mean(axis=1).T
    polydata = pv.PolyData.from_regular_faces(
        np.asarray(surface.vertices, dtype=float), np.asarray(surface.faces)
    )
    nearest, points = polydata.find_closest_cell(centres, return_closest_point=True)
    distance = np.linalg.norm(centres - points, axis=1)
    facing = np.einsum("ij,ij->i", normal, surface.face_normals[nearest])
    chosen = (
        np.isin(nearest, triangles)
        & (distance <= tolerance)
        & (facing >= np.cos(np.radians(FACE_ANGLE_DEG)))
    )
    return boundary[chosen]


def boundaries_for_load_case(
    mesh: MeshTet, surface: trimesh.Trimesh, load_case: LoadCase
) -> list[Boundary]:
    """Solver conditions for the supports, loads and bolts of ``load_case``."""
    boundaries = []
    for support in load_case.supports:
        facets = facets_for_faces(mesh, surface, support.faces)
        axes = support.axes if support.type == "fixed" else (True, True, True)
        boundaries.append(Boundary(support.type, facets, name=support.name, axes=axes))
    for load in load_case.loads:
        facets = facets_for_faces(mesh, surface, load.faces)
        value = np.array(load.force, dtype=float) if load.type == "force" else load.pressure
        boundaries.append(Boundary(load.type, facets, value, name=load.name))
    for bolt in load_case.bolts:
        boundaries += bolt_boundaries(mesh, surface, bolt)
    return boundaries


def bolt_boundaries(mesh: MeshTet, surface: trimesh.Trimesh, bolt) -> list[Boundary]:
    """A bolt (pedido 26): the hole wall on a rigid spider (RBE2) to the bolt axis, with
    the bolt's force there, or held when the bolt holds the part; the preload pushing on
    the bearing faces around both ends (or, with one end only, back on the hole wall)."""
    from fea3d.core.geometry.holes import fit_hole

    hole = fit_hole(surface, bolt.faces, bolt.washer)
    wall = facets_for_faces(mesh, surface, bolt.faces)
    if bolt.holds:
        result = [Boundary("fixed", wall, name=bolt.name)]
    else:
        force = np.array(bolt.force, dtype=float)
        result = [Boundary("rigid", wall, force, name=bolt.name, point=hole.centre)]
    if bolt.preload > 0:
        ends = [e for e in hole.ends if len(e)]
        if not ends:
            raise SolverError(f"no flat face around the ends of the hole of '{bolt.name}'")
        for k, end in enumerate(hole.ends):
            if not len(end):
                continue
            facing = -1.0 if k == 0 else 1.0  # outward normal of that end, along the axis
            push = -facing * bolt.preload * hole.axis
            facets = facets_for_faces(mesh, surface, end)
            result.append(Boundary("force", facets, push, name=f"{bolt.name} preload {k}"))
        if len(ends) == 1:  # into a thread: the hole wall pulls back
            k = 0 if len(hole.ends[0]) else 1
            facing = -1.0 if k == 0 else 1.0
            back = facing * bolt.preload * hole.axis
            result.append(Boundary("force", wall, back, name=f"{bolt.name} thread"))
    return result
