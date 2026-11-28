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

The system is solved directly when small. Big ones (pedido 25: up to ~3 million bricks
on an 18 GB laptop) by conjugate gradients in double precision on an element-by-element
operator (no assembled matrix in double precision: it would not fit), preconditioned by
smoothed-aggregation multigrid (pyamg, rigid motions as near-null space) built on the
matrix assembled in single precision as 3 x 3 node blocks, and cycled on all cores
(:mod:`fea3d.core.solver.multigrid`).
"""

from collections.abc import Sequence
from dataclasses import dataclass, field

import numba
import numpy as np
import pyamg
import scipy.sparse as sp
import scipy.sparse.csgraph as csgraph
import scipy.sparse.linalg as spl
import trimesh

from fea3d.core.geometry.voxelize import VoxelGrid
from fea3d.core.materials.elasticity import in_plane_average, rotate_stiffness, rotation_about_z
from fea3d.core.solver.multigrid import ParallelVCycle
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
    # Corner (i, j, k) as one integer, so that the shared corners are found by a 1-D sort.
    span = ijk.max(axis=0) + 2
    corner_ijk = ijk[:, None, :] + CORNERS[None, :, :]  # (M, 8, 3)
    keys = corner_ijk[..., 0] + span[0] * (corner_ijk[..., 1] + span[1] * corner_ijk[..., 2])
    del corner_ijk
    unique_keys, inverse = np.unique(keys.ravel(), return_inverse=True)
    del keys
    unique = np.column_stack(
        [
            unique_keys % span[0],
            (unique_keys // span[0]) % span[1],
            unique_keys // (span[0] * span[1]),
        ]
    )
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


def voxel_stiffness(
    grid: VoxelGrid, mesh: HexMesh, bead_stiffness: np.ndarray, bond: np.ndarray | None = None
) -> np.ndarray:
    """(M, 6, 6) global stiffness of each brick, from the bead material in bead axes.

    ``bond`` (pedido 35), the degree of healing of each voxel's layer interface (per row
    of ``grid``), softens the terms across the layers (:func:`healing.bond_stiffness`).
    """
    bead = np.asarray(bead_stiffness, dtype=float)
    rows = mesh.voxels
    aligned = rotate_stiffness(bead, rotation_about_z(np.degrees(grid.angle[rows])))
    spread = in_plane_average(bead)
    c = grid.coherence[rows][:, None, None]
    fraction = np.minimum(grid.fraction[rows], MAX_FRACTION)[:, None, None]
    stiffness = fraction * (c * aligned + (1 - c) * spread)
    if bond is not None:
        from fea3d.core.thermal.healing import bond_stiffness

        stiffness = bond_stiffness(stiffness, np.asarray(bond)[rows])
    return stiffness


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


def node_graph(mesh: HexMesh) -> sp.csr_matrix:
    """Which nodes share a brick: the sparsity of the matrix, one 3 x 3 block per pair.

    Sorted column indices (int32), so a block is found by bisection.
    """
    m, n = len(mesh), len(mesh.nodes)
    incidence = sp.csr_matrix(
        (
            np.ones(mesh.elements.size, dtype=np.int8),
            mesh.elements.ravel().astype(np.int32),
            np.arange(0, 8 * m + 1, 8, dtype=np.int64),
        ),
        shape=(m, n),
    )
    graph = (incidence.T.tocsr() @ incidence).tocsr()
    graph.sort_indices()
    graph.indices = graph.indices.astype(np.int32, copy=False)
    return graph


@numba.njit(cache=True)
def _block_positions(indptr, indices, elements):  # pragma: no cover - compiled
    """(M, 8, 8) position of block (node a, node b) of each brick in the block arrays."""
    m = elements.shape[0]
    where = np.empty((m, 8, 8), dtype=np.int64)
    for e in range(m):
        for a in range(8):
            row = elements[e, a]
            lo0, hi0 = indptr[row], indptr[row + 1]
            for b in range(8):
                col = elements[e, b]
                lo, hi = lo0, hi0
                while lo < hi:
                    mid = (lo + hi) // 2
                    if indices[mid] < col:
                        lo = mid + 1
                    else:
                        hi = mid
                where[e, a, b] = lo
    return where


@numba.njit(cache=True)
def _scatter(data, where, Ke):  # pragma: no cover - compiled
    for e in range(Ke.shape[0]):
        for a in range(8):
            for b in range(8):
                p = where[e, a, b]
                for i in range(3):
                    for j in range(3):
                        data[p, i, j] += Ke[e, 3 * a + i, 3 * b + j]


def assemble(
    mesh: HexMesh,
    stiffness: np.ndarray,
    graph: sp.csr_matrix | None = None,
    dtype=np.float64,
):
    """The stiffness matrix as 3 x 3 blocks (scipy BSR), one block per pair of nodes that
    share a brick. Element matrices are made in chunks (a matrix product per brick size)
    and added straight into the blocks, without an intermediate copy of the matrix.
    ``dtype`` float32 halves the memory of big models (see :func:`solve_voxels`)."""
    graph = node_graph(mesh) if graph is None else graph
    n = len(mesh.nodes)
    shapes, group = _size_groups(mesh.sizes)
    tensors = [shape_tensor(s).reshape(36, 576) for s in shapes]
    data = np.zeros((graph.nnz, 3, 3), dtype=dtype)
    for start in range(0, len(mesh), CHUNK_ELEMENTS):
        part = slice(start, start + CHUNK_ELEMENTS)
        C, g = stiffness[part].reshape(-1, 36), group[part]
        Ke = np.empty((len(C), 576))
        for k, P in enumerate(tensors):
            mine = g == k
            if mine.any():
                Ke[mine] = C[mine] @ P
        where = _block_positions(graph.indptr, graph.indices, mesh.elements[part])
        _scatter(data, where, Ke.reshape(-1, 24, 24))
    return sp.bsr_matrix((data, graph.indices, graph.indptr), shape=(3 * n, 3 * n))


@numba.njit(cache=True)
def _hold(data, indptr, indices, held):  # pragma: no cover - compiled
    """Held displacements in place: their rows and columns zero, 1 on the diagonal."""
    for row in range(indptr.shape[0] - 1):
        for p in range(indptr[row], indptr[row + 1]):
            col = indices[p]
            for i in range(3):
                for j in range(3):
                    if held[row, i] or held[col, j]:
                        data[p, i, j] = 1.0 if (row == col and i == j) else 0.0


@numba.njit(parallel=True, cache=True)
def _element_matvec(elements, colour_start, order, group, Bq, weights, C, x, y):
    """y += sum_e K_e x_e, with K_e = sum_q w B_q^T C_e B_q, without storing any K_e.

    Elements are taken a colour at a time (bricks of one colour share no node), in
    parallel within a colour, so the sums into ``y`` never collide."""  # pragma: no cover
    for c in range(colour_start.shape[0] - 1):
        for t in numba.prange(colour_start[c], colour_start[c + 1]):
            e = order[t]
            g = group[e]
            ue = np.empty(24)
            for a in range(8):
                n = 3 * elements[e, a]
                ue[3 * a], ue[3 * a + 1], ue[3 * a + 2] = x[n], x[n + 1], x[n + 2]
            fe = np.zeros(24)
            eps = np.empty(6)
            sig = np.empty(6)
            for q in range(8):
                for i in range(6):
                    v = 0.0
                    for k in range(24):
                        v += Bq[g, q, i, k] * ue[k]
                    eps[i] = v
                for i in range(6):
                    v = 0.0
                    for j in range(6):
                        v += C[e, i, j] * eps[j]
                    sig[i] = v * weights[g]
                for k in range(24):
                    v = 0.0
                    for i in range(6):
                        v += Bq[g, q, i, k] * sig[i]
                    fe[k] += v
            for a in range(8):
                n = 3 * elements[e, a]
                y[n] += fe[3 * a]
                y[n + 1] += fe[3 * a + 1]
                y[n + 2] += fe[3 * a + 2]


class ElementOperator:
    """K x of the brick model computed element by element in double precision, with the
    held displacements as identity rows (as :func:`_hold` does to a stored matrix).

    It stores only the 6 x 6 material of each brick, about a sixth of the assembled
    matrix, which is what lets big models fit in memory."""

    def __init__(self, mesh: HexMesh, stiffness: np.ndarray, held: np.ndarray):
        shapes, group = _size_groups(mesh.sizes)
        self.group = group.astype(np.int64)
        gauss = [_gauss_b(s) for s in shapes]
        self.Bq = np.stack([b for b, _ in gauss])
        self.weights = np.array([w for _, w in gauss])
        self.C = np.ascontiguousarray(stiffness, dtype=np.float64)
        self.elements = np.ascontiguousarray(mesh.elements, dtype=np.int64)
        # Colour of a brick: parity of its corner node's position in x, y and z.
        corner = mesh.nodes[mesh.elements[:, 0]]
        steps = np.column_stack([mesh.sizes[:, 0], mesh.sizes[:, 1], np.ones(len(mesh))])
        if len(mesh):
            layer = np.searchsorted(np.unique(corner[:, 2]), corner[:, 2])
            cell = np.round(corner[:, :2] / steps[:, :2]).astype(np.int64)
            colour = (cell[:, 0] % 2) + 2 * (cell[:, 1] % 2) + 4 * (layer % 2)
        else:
            colour = np.zeros(0, dtype=np.int64)
        self.order = np.argsort(colour, kind="stable").astype(np.int64)
        self.colour_start = np.searchsorted(colour[self.order], np.arange(9)).astype(np.int64)
        self.keep = ~held.ravel()
        self.shape = (3 * len(mesh.nodes), 3 * len(mesh.nodes))

    def raw(self, x: np.ndarray) -> np.ndarray:
        """K x with no displacement held (for the reactions)."""
        y = np.zeros(self.shape[0])
        _element_matvec(
            self.elements, self.colour_start, self.order, self.group, self.Bq, self.weights,
            self.C, x, y,
        )  # fmt: skip
        return y

    def __matmul__(self, x: np.ndarray) -> np.ndarray:
        y = self.raw(np.where(self.keep, x, 0.0))
        return np.where(self.keep, y, x)


def _pcg(K, f: np.ndarray, precondition, tol: float, maxiter: int):
    """Conjugate gradients in float64, preconditioned; ``K`` is anything with ``K @ x``.
    Returns the solution and the residual norms, the first being |f|."""
    u = np.zeros_like(f)
    r = f.copy()
    z = precondition(r)
    d = z.copy()
    rz = r @ z
    norm0 = float(np.linalg.norm(f))
    residuals = [norm0]
    if norm0 == 0:
        return u, residuals
    for _ in range(maxiter):
        Kd = K @ d
        step = rz / (d @ Kd)
        u += step * d
        r -= step * Kd
        residuals.append(float(np.linalg.norm(r)))
        if residuals[-1] <= tol * norm0:
            break
        z = precondition(r)
        rz, rz_old = r @ z, rz
        d *= rz / rz_old
        d += z
    return u, residuals


def _rows(K: sp.bsr_matrix, nodes: np.ndarray) -> sp.csr_matrix:
    """A copy of the block rows of ``nodes`` (3 rows each), e.g. before they are held."""
    starts, ends = K.indptr[nodes], K.indptr[nodes + 1]
    counts = ends - starts
    take = np.repeat(starts - np.concatenate([[0], np.cumsum(counts)[:-1]]), counts)
    take += np.arange(counts.sum())
    part = sp.bsr_matrix(
        (K.data[take], K.indices[take], np.concatenate([[0], np.cumsum(counts)])),
        shape=(3 * len(nodes), K.shape[1]),
    )
    return part.tocsr()


# ----- faces, supports and loads -----


def outer_faces(mesh: HexMesh) -> OuterFaces:
    """Brick faces not shared with another brick."""
    # A face is known by its lowest corner node and its axis: the -x face of a brick is
    # the +x face of its neighbour. Faces met twice are inside.
    m = len(mesh)
    keys = np.empty(6 * m, dtype=np.int64)
    for f, (face, normal) in enumerate(FACES):
        axis = int(np.argmax(np.abs(normal)))
        lowest = face[int(np.argmin(CORNERS[list(face)].sum(axis=1)))]
        low = mesh.elements[:, lowest]
        keys[f * m : (f + 1) * m] = 3 * low.astype(np.int64) + axis
    order = np.argsort(keys, kind="stable")
    sorted_keys = keys[order]
    single = np.ones(6 * m, dtype=bool)
    same = sorted_keys[1:] == sorted_keys[:-1]
    single[1:] &= ~same
    single[:-1] &= ~same
    outside = np.sort(order[single])
    del keys, order, sorted_keys, single, same
    face_of, owner = np.divmod(outside, m)
    local = np.array([face for face, _ in FACES])
    quads = mesh.elements[owner[:, None], local[face_of]]
    normals = np.array([n for _, n in FACES], dtype=float)[face_of]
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
    timings: dict[str, float] | None = None,
) -> VoxelResult:
    """Displacements and stresses of the brick model. ``Boundary.facets`` index ``faces``.

    ``timings``, when given, gets the seconds of each stage (for the benchmark).
    """
    import time

    timings = {} if timings is None else timings
    clock = [time.perf_counter()]

    def lap(name: str) -> None:
        now = time.perf_counter()
        timings[name] = now - clock[0]
        clock[0] = now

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
    graph = node_graph(mesh)
    lap("graph")
    # The voxel model may hold stray pieces (a few voxels of a line that do not touch the
    # rest). The biggest piece is the part: its supports must hold it. Any other piece the
    # supports do not hold on its own is held still, and noted.
    count, label = csgraph.connected_components(graph, directed=False)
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
    lap("checks")

    small = free.sum() <= DIRECT_LIMIT
    supported = np.flatnonzero(held.any(axis=1) & ~loose)
    f = np.where(free, force.ravel(), 0.0)
    iterations = 0
    if small:
        K = assemble(mesh, stiffness, graph)
        del graph
        lap("assembly")
        # Held displacements as rows of the identity, in place; the rows of the supported
        # nodes are kept first, for the reactions.
        support_rows = _rows(K, supported)
        _hold(K.data, K.indptr, K.indices, held)
        lap("constraints")
        u = spl.spsolve(K.tocsc(), f)
        reaction_of = support_rows.__matmul__
    else:
        # Big models: conjugate gradients in double precision on the element operator
        # (no assembled matrix in double precision), preconditioned by algebraic multigrid
        # built on the assembled matrix in single precision. Single precision would not do
        # as the operator itself: rounding the entries stiffens a slender part by ~10 %,
        # but it is a fine approximation to precondition with.
        K = assemble(mesh, stiffness, graph, dtype=np.float32)
        del graph
        lap("assembly")
        _hold(K.data, K.indptr, K.indices, held)
        operator = ElementOperator(mesh, stiffness, held)
        lap("constraints")
        B = rigid_motions(mesh.nodes).astype(np.float32)
        B[~free] = 0
        # Smoothed aggregation on the node blocks, plain symmetric strength: a cheap
        # hierarchy (about 1.2 times the matrix) for some more iterations.
        hierarchy = pyamg.smoothed_aggregation_solver(
            K,
            B=B,
            symmetry="symmetric",
            strength="symmetric",
            improve_candidates=None,
            presmoother=None,
            postsmoother=None,
        )
        del B, K
        precondition = ParallelVCycle(hierarchy)
        del hierarchy
        lap("amg setup")
        u, residuals = _pcg(operator, f, precondition, SOLVER_TOLERANCE, MAX_ITERATIONS)
        del precondition

        def reaction_of(x: np.ndarray) -> np.ndarray:
            rows = (3 * supported[:, None] + np.arange(3)).ravel()
            return operator.raw(x)[rows]

        iterations = len(residuals) - 1
        reached = residuals[-1] / max(residuals[0], 1e-300)
        if reached > 100 * SOLVER_TOLERANCE:
            notes.append(f"the solver stopped at a relative residual of {reached:.1e}")
        u[~free] = 0.0
    lap("solve")
    supported_force = force[supported].ravel()
    reaction = (reaction_of(u) - supported_force).reshape(-1, 3).sum(axis=0)
    displacement = u.reshape(-1, 3)

    shapes, group = _size_groups(mesh.sizes)
    dofs = (3 * mesh.elements[:, :, None] + np.arange(3)).reshape(len(mesh), 24)
    strain = np.empty((len(mesh), 6))
    for g, size in enumerate(shapes):
        mine = group == g
        strain[mine] = u[dofs[mine]] @ centre_b(size).T
    stress = np.einsum("eij,ej->ei", stiffness, strain)
    lap("stresses")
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
