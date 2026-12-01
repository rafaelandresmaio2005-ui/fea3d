"""Surface mesh of a part and selection of faces on it.

A mesh file has only triangles, but a user picks *faces*: a flat side, the inside
of a hole. Clicking one triangle selects the face it belongs to by growing across
neighbouring triangles while the angle between their normals stays below a limit
(:meth:`SurfaceMesh.grow_face`). Coordinates are in mm, the unit of STL files from
Orca Slicer and Bambu Studio.
"""

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import trimesh
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import breadth_first_order

DEFAULT_MAX_ANGLE_DEG = 20.0
FLAT_TOLERANCE_DEG = 0.5


@dataclass(frozen=True)
class FaceSelection:
    """Summary of a set of triangles: area (mm^2), mean normal and flatness."""

    triangles: np.ndarray
    area: float
    #: Area-weighted mean outward normal (unit vector); None when the normals cancel
    #: out, as on the full inside of a hole.
    normal: np.ndarray | None
    centroid: np.ndarray
    #: Largest angle (degrees) between a triangle's normal and the mean normal.
    max_deviation_deg: float

    @property
    def is_flat(self) -> bool:
        return self.normal is not None and self.max_deviation_deg <= FLAT_TOLERANCE_DEG


class SurfaceMesh:
    """A closed triangle mesh with merged vertices, so neighbouring triangles are known."""

    def __init__(self, mesh: trimesh.Trimesh):
        if len(mesh.faces) == 0:
            raise ValueError("the mesh has no triangles")
        self.mesh = mesh

    @classmethod
    def load(cls, path: str | Path) -> "SurfaceMesh":
        mesh = trimesh.load_mesh(Path(path), process=True)  # process merges duplicate vertices
        if not isinstance(mesh, trimesh.Trimesh):
            raise ValueError(f"{Path(path).name} does not contain a single triangle mesh")
        return cls(mesh)

    @property
    def vertices(self) -> np.ndarray:
        return self.mesh.vertices

    @property
    def triangles(self) -> np.ndarray:
        return self.mesh.faces

    @property
    def n_triangles(self) -> int:
        return len(self.mesh.faces)

    def grow_face(self, seed: int, max_angle_deg: float = DEFAULT_MAX_ANGLE_DEG) -> np.ndarray:
        """Triangles reachable from ``seed`` without crossing an edge sharper than the limit.

        The limit compares neighbouring triangles, so a round hole made of many
        small facets is selected whole while its sharp edge with a flat side stops it.
        """
        if not 0 <= seed < self.n_triangles:
            raise IndexError(f"triangle {seed} does not exist (mesh has {self.n_triangles})")
        pairs = self.mesh.face_adjacency
        smooth = pairs[self.mesh.face_adjacency_angles <= np.radians(max_angle_deg)]
        n = self.n_triangles
        graph = coo_matrix(
            (np.ones(len(smooth), dtype=np.int8), (smooth[:, 0], smooth[:, 1])), shape=(n, n)
        ).tocsr()
        order = breadth_first_order(graph, seed, directed=False, return_predecessors=False)
        return np.sort(order)

    def grow_flat(self, seed: int, max_angle_deg: float = 5.0) -> np.ndarray:
        """Triangles reachable from ``seed`` that all face the same way as it.

        Unlike :meth:`grow_face`, the limit compares each triangle with the seed, so a
        flat wall stops where a rounded corner starts to turn away from it.
        """
        if not 0 <= seed < self.n_triangles:
            raise IndexError(f"triangle {seed} does not exist (mesh has {self.n_triangles})")
        normals = self.mesh.face_normals
        facing = normals @ normals[seed] >= np.cos(np.radians(max_angle_deg))
        pairs = self.mesh.face_adjacency
        same = pairs[facing[pairs[:, 0]] & facing[pairs[:, 1]]]
        n = self.n_triangles
        graph = coo_matrix(
            (np.ones(len(same), dtype=np.int8), (same[:, 0], same[:, 1])), shape=(n, n)
        ).tocsr()
        order = breadth_first_order(graph, seed, directed=False, return_predecessors=False)
        return np.sort(order)

    def describe(self, triangles: np.ndarray) -> FaceSelection:
        triangles = np.unique(np.asarray(triangles, dtype=np.int64))
        if triangles.size == 0:
            raise ValueError("no triangles selected")
        if triangles[0] < 0 or triangles[-1] >= self.n_triangles:
            raise IndexError("triangle index out of range")

        areas = self.mesh.area_faces[triangles]
        normals = self.mesh.face_normals[triangles]
        area = float(areas.sum())
        centroid = (self.mesh.triangles_center[triangles] * areas[:, None]).sum(axis=0) / area
        summed = (normals * areas[:, None]).sum(axis=0)
        length = float(np.linalg.norm(summed))

        # Normals cancelling to under 1 % of the area mean no single direction exists.
        if length <= 1e-2 * area:
            return FaceSelection(triangles, area, None, centroid, 180.0)
        normal = summed / length
        cosines = np.clip(normals @ normal, -1.0, 1.0)
        deviation = float(np.degrees(np.arccos(cosines.min())))
        return FaceSelection(triangles, area, normal, centroid, deviation)
