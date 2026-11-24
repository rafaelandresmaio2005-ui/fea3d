"""Level N2 solver (1): one hexahedron per voxel of the printed toolpath (pedido 24).

The voxels of :mod:`fea3d.core.geometry.voxelize` become trilinear 8-node bricks (H8):
one per voxel with plastic, as wide as the voxel and as high as its layer, so the mesh
follows the layers and every element knows where its beads point. Each element gets:

- the bead material (in bead axes) turned about Z to the voxel's bead direction;
- where the beads of a voxel do not agree (coherence c < 1, e.g. two layers crossing in
  one voxel), a mix: ``c * C(direction) + (1 - c) * C averaged over the layer plane``;
- times the voxel's fraction of plastic, up to 1.5. A fraction above 1 is mostly plastic
  the grid "lent" from a neighbour (a line's footprint does not follow the voxel edges:
  the fraction of a solid layer varies a few % about 1 from voxel to voxel); capping it
  at 1 made a solid bar 4 % too soft, at 1.5 it keeps the mean (pedido 24). Higher
  values, where lines really pile up, are capped.

Voxels with almost no plastic (below ``min_fraction``) are left out.

All the elements are boxes and only a few heights occur, so each element matrix is
``sum_ab C_ab P_ab(h)``, with the 6 x 6 tensors ``P_ab = int B_a^T B_b`` computed once per
height (2 x 2 x 2 Gauss points, exact for boxes); the global matrix is assembled in
chunks. Supports and loads act on the outer faces of the voxels, picked from the faces of
the part (as in N1: nearest surface triangle among the chosen ones, close enough, facing
the same way). Voxel faces are axis-aligned, so a sliding support holds the one
displacement component normal to each face. Parts of the voxel model not connected to
any support (stray voxels) are held still and noted.

The system is solved directly when small, else by conjugate gradients with smoothed-
aggregation AMG and the rigid motions as near-null space, as in N1.
"""

from collections.abc import Sequence
from dataclasses import dataclass, field

import numpy as np
import pyamg
import scipy.sparse as sp
import scipy.sparse.csgraph as csgraph
import scipy.sparse.linalg as spl
import trimesh

from fea3d.core.geometry.voxelize import VoxelGrid
from fea3d.core.materials.elasticity import in_plane_average, rotate_stiffness, rotation_about_z
from fea3d.core.solver.static import (
    DIRECT_LIMIT,
    MAX_ITERATIONS,
    SOLVER_TOLERANCE,
    Boundary,
    SolverError,
)

#: Voxels with less plastic than this (fraction of the voxel) are not elements.
MIN_FRACTION = 0.02
#: The fraction of plastic that counts for the stiffness is capped here.
MAX_FRACTION = 1.5
#: Brick corners (i, j, k offsets), in the usual H8 order.
CORNERS = np.array(
    [[0, 0, 0], [1, 0, 0], [1, 1, 0], [0, 1, 0], [0, 0, 1], [1, 0, 1], [1, 1, 1], [0, 1, 1]]
)
#: The 6 faces of a brick: local corners (counter-clockwise seen from outside) and normal.
FACES = (
    ((0, 3, 2, 1), (0, 0, -1)),
    ((4, 5, 6, 7), (0, 0, 1)),
    ((0, 1, 5, 4), (0, -1, 0)),
    ((2, 3, 7, 6), (0, 1, 0)),
    ((0, 4, 7, 3), (-1, 0, 0)),
    ((1, 2, 6, 5), (1, 0, 0)),
)
CHUNK_ELEMENTS = 20_000
_MOTIONS = (
    "move along x",
    "move along y",
    "move along z",
    "turn about x",
    "turn about y",
    "turn about z",
)


@dataclass(frozen=True)
class HexMesh:
    """Bricks of the voxels kept: nodes (N, 3), elements (M, 8), and for each element its
    voxel (row of the VoxelGrid) and its size (dx, dy, dz)."""

    nodes: np.ndarray
    elements: np.ndarray
    voxels: np.ndarray
    sizes: np.ndarray  # (M, 3)

    def __len__(self) -> int:
        return len(self.elements)

    @property
    def volumes(self) -> np.ndarray:
        return self.sizes.prod(axis=1)

    @property
    def centres(self) -> np.ndarray:
        return self.nodes[self.elements].mean(axis=1)


@dataclass(frozen=True)
class OuterFaces:
    """The faces of the bricks on the outside of the voxel model."""

    nodes: np.ndarray  # (F, 4) node ids
    normals: np.ndarray  # (F, 3) outward, axis-aligned
    areas: np.ndarray  # (F,)
    centres: np.ndarray  # (F, 3)
    elements: np.ndarray  # (F,) the brick each face belongs to

    def __len__(self) -> int:
        return len(self.nodes)


def hex_mesh(grid: VoxelGrid, min_fraction: float = MIN_FRACTION) -> HexMesh:
    """Bricks for the voxels with at least ``min_fraction`` of plastic."""
    voxels = np.flatnonzero(grid.fraction >= min_fraction)
    if not len(voxels):
        raise SolverError("no voxel has enough plastic to be an element")
    ijk = grid.index[voxels].astype(np.int64)
    corner_ijk = ijk[:, None, :] + CORNERS[None, :, :]  # (M, 8, 3)
    flat = corner_ijk.reshape(-1, 3)
    unique, inverse = np.unique(flat, axis=0, return_inverse=True)
    nodes = np.column_stack(
        [
            grid.origin[0] + unique[:, 0] * grid.size,
            grid.origin[1] + unique[:, 1] * grid.size,
            grid.z_bounds[unique[:, 2]],
        ]
    )
    heights = np.diff(grid.z_bounds)[ijk[:, 2]]
    sizes = np.column_stack([np.full(len(ijk), grid.size), np.full(len(ijk), grid.size), heights])
    return HexMesh(nodes, inverse.reshape(-1, 8), voxels, sizes)


def voxel_stiffness(grid: VoxelGrid, mesh: HexMesh, bead_stiffness: np.ndarray) -> np.ndarray:
    """(M, 6, 6) global stiffness of each brick, from the bead material in bead axes."""
    bead = np.asarray(bead_stiffness, dtype=float)
    rows = mesh.voxels
    aligned = rotate_stiffness(bead, rotation_about_z(np.degrees(grid.angle[rows])))
    spread = in_plane_average(bead)
    c = grid.coherence[rows][:, None, None]
    fraction = np.minimum(grid.fraction[rows], MAX_FRACTION)[:, None, None]
    return fraction * (c * aligned + (1 - c) * spread)


# ----- element matrices -----


def _gauss_b(size: np.ndarray) -> tuple[np.ndarray, float]:
    """(8 points, 6, 24) strain-displacement matrices of a box, and each point's weight."""
    g = 1 / np.sqrt(3)
    points = np.array([[a, b, c] for a in (-g, g) for b in (-g, g) for c in (-g, g)])
    signs = 2 * CORNERS - 1  # (8, 3) of +-1
    B = np.zeros((8, 6, 24))
    for q, (xi, eta, zeta) in enumerate(points):
        local = np.stack([xi, eta, zeta])
        # dN/dxi_d = s_d / 8 * prod_{e != d} (1 + s_e x_e)
        factors = 1 + signs * local  # (8, 3)
        grads = np.empty((8, 3))
        for d in range(3):
            others = [e for e in range(3) if e != d]
            grads[:, d] = signs[:, d] / 8 * factors[:, others[0]] * factors[:, others[1]]
        grads *= 2 / size  # to physical coordinates
        for a in range(8):
            gx, gy, gz = grads[a]
            col = 3 * a
            B[q, 0, col], B[q, 1, col + 1], B[q, 2, col + 2] = gx, gy, gz
            B[q, 3, col + 1], B[q, 3, col + 2] = gz, gy
            B[q, 4, col], B[q, 4, col + 2] = gz, gx
            B[q, 5, col], B[q, 5, col + 1] = gy, gx
    return B, float(np.prod(size)) / 8


def shape_tensor(size: np.ndarray) -> np.ndarray:
    """P (6, 6, 24, 24) with K_e = sum_ab C_ab P_ab for a box of ``size``."""
    B, weight = _gauss_b(np.asarray(size, dtype=float))
    return weight * np.einsum("qak,qbl->abkl", B, B)


def centre_b(size: np.ndarray) -> np.ndarray:
    """(6, 24) strain-displacement matrix at the centre of a box."""
    B, _ = _gauss_b(np.asarray(size, dtype=float))
    return B.mean(axis=0)  # the mean of the 2x2x2 points is the centre value (linear in x)


def _size_groups(sizes: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    rounded = np.round(sizes, 9)
    return np.unique(rounded, axis=0, return_inverse=True)


def assemble(mesh: HexMesh, stiffness: np.ndarray) -> sp.csr_matrix:
    n = 3 * len(mesh.nodes)
    shapes, group = _size_groups(mesh.sizes)
    tensors = [shape_tensor(s) for s in shapes]
    dofs = (3 * mesh.elements[:, :, None] + np.arange(3)).reshape(len(mesh), 24)
    K = sp.csr_matrix((n, n))
    for start in range(0, len(mesh), CHUNK_ELEMENTS):
        part = slice(start, start + CHUNK_ELEMENTS)
        C, g = stiffness[part], group[part]
        Ke = np.empty((len(C), 24, 24))
        for s, P in enumerate(tensors):
            mine = g == s
            if mine.any():
                Ke[mine] = np.einsum("eab,abkl->ekl", C[mine], P)
        d = dofs[part]
        rows = np.repeat(d, 24, axis=1).ravel()
        cols = np.tile(d, (1, 24)).ravel()
        K = K + sp.csr_matrix((Ke.ravel(), (rows, cols)), shape=(n, n))
    return K


# ----- faces, supports and loads -----


def outer_faces(mesh: HexMesh) -> OuterFaces:
    """Brick faces not shared with another brick."""
    quads = np.concatenate([mesh.elements[:, list(face)] for face, _ in FACES])
    normals = np.repeat(np.array([n for _, n in FACES], dtype=float), len(mesh), axis=0)
    owner = np.tile(np.arange(len(mesh)), len(FACES))
    key = np.sort(quads, axis=1)
    _, inverse, counts = np.unique(key, axis=0, return_inverse=True, return_counts=True)
    outside = counts[inverse] == 1
    quads, normals, owner = quads[outside], normals[outside], owner[outside]
    corners = mesh.nodes[quads]
    centres = corners.mean(axis=1)
    areas = (
        np.linalg.norm(
            np.cross(corners[:, 2] - corners[:, 0], corners[:, 3] - corners[:, 1]), axis=1
        )
        / 2
    )
    return OuterFaces(quads, normals, areas, centres, owner)


def faces_on_surface(
    faces: OuterFaces,
    surface: trimesh.Trimesh,
    triangles: Sequence[int],
    tolerance: float,
    angle_deg: float = 60.0,
) -> np.ndarray:
    """Outer faces lying on the chosen ``triangles`` of the part's surface.

    A voxel face is a step on a slanted surface, so the angle allowed is wider than in N1
    and the tolerance is about a voxel.
    """
    import pyvista as pv

    triangles = np.asarray(triangles, dtype=np.int64)
    if len(triangles) and (triangles.min() < 0 or triangles.max() >= len(surface.faces)):
        raise SolverError(f"face ids must be below {len(surface.faces)}")
    polydata = pv.PolyData.from_regular_faces(
        np.asarray(surface.vertices, dtype=float), np.asarray(surface.faces)
    )
    nearest, points = polydata.find_closest_cell(faces.centres, return_closest_point=True)
    distance = np.linalg.norm(faces.centres - points, axis=1)
    facing = np.einsum("ij,ij->i", faces.normals, surface.face_normals[nearest])
    chosen = (
        np.isin(nearest, triangles)
        & (distance <= tolerance)
        & (facing >= np.cos(np.radians(angle_deg)))
    )
    return np.flatnonzero(chosen)


def rigid_motions(nodes: np.ndarray) -> np.ndarray:
    n = len(nodes)
    motions = np.zeros((3 * n, 6))
    x, y, z = nodes.T
    for c in range(3):
        motions[c::3, c] = 1
    motions[1::3, 3], motions[2::3, 3] = -z, y
    motions[0::3, 4], motions[2::3, 4] = z, -x
    motions[0::3, 5], motions[1::3, 5] = -y, x
    return motions


def _free_motions(nodes: np.ndarray, constrained: np.ndarray) -> list[str]:
    """Rigid motions of the part that the held dofs (``constrained``) do not stop."""
    motions = rigid_motions(nodes)
    scale = np.linalg.norm(motions, axis=0)
    rows = motions[constrained] / np.where(scale > 0, scale, 1)
    if not len(rows):
        return list(_MOTIONS)
    w, v = np.linalg.eigh(rows.T @ rows)
    free = v[:, w < 1e-10 * max(w.max(), 1e-300)]
    return sorted({_MOTIONS[int(np.argmax(np.abs(m)))] for m in free.T})


@dataclass(frozen=True)
class VoxelResult:
    mesh: HexMesh
    displacement: np.ndarray  # (N, 3) mm
    stress: np.ndarray  # (M, 6) at each brick's centre, global axes, MPa
    reaction: np.ndarray  # (3,) N
    applied: np.ndarray  # (3,) N
    iterations: int
    dofs: int
    notes: tuple[str, ...] = field(default=())

    @property
    def max_displacement(self) -> float:
        return float(np.linalg.norm(self.displacement, axis=1).max())

    @property
    def von_mises(self) -> np.ndarray:
        s = self.stress
        normal = (s[:, 0] - s[:, 1]) ** 2 + (s[:, 1] - s[:, 2]) ** 2 + (s[:, 2] - s[:, 0]) ** 2
        return np.sqrt(0.5 * normal + 3 * (s[:, 3] ** 2 + s[:, 4] ** 2 + s[:, 5] ** 2))

    @property
    def equilibrium_error(self) -> float:
        scale = max(float(np.linalg.norm(self.applied)), 1e-30)
        return float(np.linalg.norm(self.reaction + self.applied) / scale)


def solve_voxels(
    mesh: HexMesh,
    stiffness: np.ndarray,
    faces: OuterFaces,
    boundaries: Sequence[Boundary],
) -> VoxelResult:
    """Displacements and stresses of the brick model. ``Boundary.facets`` index ``faces``."""
    stiffness = np.asarray(stiffness, dtype=float)
    if stiffness.shape != (len(mesh), 6, 6):
        raise SolverError(f"need one 6x6 stiffness per brick ({len(mesh)}), got {stiffness.shape}")
    if not any(b.kind in ("fixed", "sliding") for b in boundaries):
        raise SolverError("the part has no supports")
    n_nodes = len(mesh.nodes)
    held = np.zeros((n_nodes, 3), dtype=bool)
    force = np.zeros((n_nodes, 3))
    applied = np.zeros(3)
    for boundary in boundaries:
        facets = np.asarray(boundary.facets)
        quads = faces.nodes[facets]
        if boundary.kind == "fixed":
            nodes = np.unique(quads)
            for axis in range(3):
                if boundary.axes[axis]:
                    held[nodes, axis] = True
        elif boundary.kind == "sliding":
            axis = np.argmax(np.abs(faces.normals[facets]), axis=1)
            held[quads.ravel(), np.repeat(axis, 4)] = True
        elif boundary.kind == "force":
            total = np.asarray(boundary.value, dtype=float)
            share = faces.areas[facets] / faces.areas[facets].sum()
            np.add.at(force, quads.ravel(), np.repeat(share, 4)[:, None] * total / 4)
            applied += total
        else:  # pressure, pushing into the part
            p = float(boundary.value)
            loads = -p * faces.normals[facets] * faces.areas[facets, None]
            np.add.at(force, quads.ravel(), np.repeat(loads / 4, 4, axis=0))
            applied += loads.sum(axis=0)

    notes = []
    # The voxel model may hold stray pieces (a few voxels of a line that do not touch the
    # rest). The biggest piece is the part: its supports must hold it. Any other piece the
    # supports do not hold on its own is held still, and noted.
    incidence = sp.csr_matrix(
        (np.ones(mesh.elements.size), (np.repeat(np.arange(len(mesh)), 8), mesh.elements.ravel())),
        shape=(len(mesh), n_nodes),
    )
    count, label = csgraph.connected_components(incidence.T @ incidence, directed=False)
    piece_size = np.bincount(label[mesh.elements[:, 0]], minlength=count)
    main = int(np.argmax(piece_size))
    if names := _free_motions(mesh.nodes[label == main], held[label == main].ravel()):
        raise SolverError("the supports leave the part free to " + ", ".join(names))
    loose = np.zeros(n_nodes, dtype=bool)
    if count > 1:
        order = np.argsort(label, kind="stable")
        bounds = np.searchsorted(label[order], np.arange(count + 1))
        for piece in range(count):
            if piece == main:
                continue
            nodes = order[bounds[piece] : bounds[piece + 1]]
            if _free_motions(mesh.nodes[nodes], held[nodes].ravel()):
                loose[nodes] = True
    if loose.any():
        voxels = int(loose[mesh.elements[:, 0]].sum())
        notes.append(f"{voxels} voxels in pieces the supports do not hold were held still")
        if (force[loose] != 0).any():
            notes.append("some load falls on pieces the supports do not hold")
        held[loose] = True
    free = ~held.ravel()

    K = assemble(mesh, stiffness)
    f = force.ravel()
    K_free = K[free][:, free].tocsr()
    f_free = f[free]
    iterations = 0
    if K_free.shape[0] <= DIRECT_LIMIT:
        q = spl.spsolve(K_free.tocsc(), f_free)
    else:
        solver = pyamg.smoothed_aggregation_solver(
            K_free,
            B=rigid_motions(mesh.nodes)[free],
            symmetry="symmetric",
            strength=("symmetric", {"theta": 0.05}),
        )
        residuals: list[float] = []
        q = solver.solve(
            f_free, tol=SOLVER_TOLERANCE, accel="cg", maxiter=MAX_ITERATIONS, residuals=residuals
        )
        iterations = len(residuals)
        reached = residuals[-1] / max(residuals[0], 1e-300)
        if reached > 100 * SOLVER_TOLERANCE:
            notes.append(f"the solver stopped at a relative residual of {reached:.1e}")
    u = np.zeros(3 * n_nodes)
    u[free] = q
    residual = K @ u - f
    reaction = residual.reshape(-1, 3)[held.any(axis=1) & ~loose].sum(axis=0)
    displacement = u.reshape(-1, 3)

    shapes, group = _size_groups(mesh.sizes)
    dofs = (3 * mesh.elements[:, :, None] + np.arange(3)).reshape(len(mesh), 24)
    strain = np.empty((len(mesh), 6))
    for g, size in enumerate(shapes):
        mine = group == g
        strain[mine] = u[dofs[mine]] @ centre_b(size).T
    stress = np.einsum("eij,ej->ei", stiffness, strain)
    return VoxelResult(
        mesh=mesh,
        displacement=displacement,
        stress=stress,
        reaction=reaction,
        applied=applied,
        iterations=iterations,
        dofs=int(free.sum()),
        notes=tuple(notes),
    )
