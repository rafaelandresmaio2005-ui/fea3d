"""Linear static analysis of an anisotropic solid on tetrahedra.

Every element has its own 6x6 stiffness in global axes (Voigt order and engineering shear
as in :mod:`fea3d.core.materials.elasticity`): the material turned to the element's bead
axes. Elements are quadratic tetrahedra (P2) by default, which bend correctly; linear ones
(P1) are much too stiff in bending (pedido 03). Shape functions come from scikit-fem;
the element matrices are built all at once with numpy (~2 s for 55 000 P2 elements).

Boundary conditions act on sets of boundary facets of the mesh:

- **force**: a total force vector spread uniformly over the facets' area;
- **pressure**: normal to the surface, positive pushes into the part;
- **fixed**: every displacement zero, or only those along some axes (``axes``);
- **sliding**: the displacement normal to the surface is zero at each node, so the
  surface can slide along itself. On a curved surface each node uses its own normal; a
  node on two sliding surfaces at an angle keeps only the direction along both.

Constraints are imposed by giving each node its free directions and solving for those
only. Before solving, the supports are checked: if some rigid motion of the whole part
satisfies them all, the part would fly away, and the analysis stops naming the motions
left free.

The system is solved by conjugate gradients with smoothed-aggregation AMG (pyamg) and the
six rigid motions as near-null space; small systems are solved directly.
"""

from collections.abc import Sequence
from dataclasses import dataclass, field

import numpy as np
import pyamg
import scipy.sparse as sp
import scipy.sparse.linalg as spl
from skfem import Basis, ElementTetP1, ElementTetP2, ElementVector, FacetBasis, LinearForm, MeshTet

#: Relative residual at which the iterative solver stops.
SOLVER_TOLERANCE = 1e-8
#: Systems with fewer unknowns than this are solved directly.
DIRECT_LIMIT = 30_000
MAX_ITERATIONS = 5_000

_ELEMENTS = {1: ElementTetP1, 2: ElementTetP2}
_MOTIONS = (
    "move along x",
    "move along y",
    "move along z",
    "turn about x",
    "turn about y",
    "turn about z",
)
_KINDS = ("force", "pressure", "fixed", "sliding", "rigid")


class SolverError(ValueError):
    """The model cannot be solved (missing supports, bad input, no convergence)."""


@dataclass(frozen=True)
class Boundary:
    """A condition on a set of boundary facets (indices into ``mesh.facets``)."""

    kind: str  # "force", "pressure", "fixed" or "sliding"
    facets: np.ndarray
    value: np.ndarray | float | None = None  # N (3,) for force, MPa for pressure
    name: str = ""
    #: For "fixed": which of x, y, z are held (all by default).
    axes: tuple[bool, bool, bool] = (True, True, True)
    #: For "rigid" (RBE2, pedido 26): the facets move as one rigid body with a master
    #: node at ``point``, where the force ``value`` (3,) acts.
    point: np.ndarray | None = None

    def __post_init__(self):
        if self.kind not in _KINDS:
            raise SolverError(f"unknown boundary condition '{self.kind}'")
        if len(self.facets) == 0:
            raise SolverError(f"'{self.name or self.kind}' has no facets on the mesh")
        if self.kind == "rigid" and (np.shape(self.value) != (3,) or self.point is None):
            raise SolverError(f"the rigid link '{self.name}' needs a point and a force")
        if self.kind == "force" and np.shape(self.value) != (3,):
            raise SolverError(f"the force '{self.name}' needs three components")
        if self.kind == "pressure" and np.ndim(self.value) != 0:
            raise SolverError(f"the pressure '{self.name}' needs one value")
        if not any(self.axes):
            raise SolverError(f"'{self.name or self.kind}' holds no axis")


@dataclass(frozen=True)
class StaticResult:
    mesh: MeshTet
    order: int
    displacement: np.ndarray  # (N dofs,) interleaved x, y, z (mm)
    stress: np.ndarray  # (M, 6) mean stress of each element, global axes (MPa)
    reaction: np.ndarray  # (3,) total force the supports exert on the part (N)
    applied: np.ndarray  # (3,) total applied force (N)
    iterations: int  # 0 for a direct solve
    dofs: int  # unknowns after the supports
    notes: tuple[str, ...] = field(default=())

    @property
    def nodal_displacement(self) -> np.ndarray:
        """(vertices, 3) displacement of the mesh vertices (mm)."""
        return self.displacement[: 3 * self.mesh.nvertices].reshape(-1, 3)

    @property
    def max_displacement(self) -> float:
        return float(np.linalg.norm(self.nodal_displacement, axis=1).max())

    @property
    def von_mises(self) -> np.ndarray:
        s = self.stress
        normal = (s[:, 0] - s[:, 1]) ** 2 + (s[:, 1] - s[:, 2]) ** 2 + (s[:, 2] - s[:, 0]) ** 2
        return np.sqrt(0.5 * normal + 3 * (s[:, 3] ** 2 + s[:, 4] ** 2 + s[:, 5] ** 2))

    @property
    def equilibrium_error(self) -> float:
        """|reaction + applied| / |applied|: zero when the forces balance."""
        scale = max(float(np.linalg.norm(self.applied)), 1e-30)
        return float(np.linalg.norm(self.reaction + self.applied) / scale)


def strain_matrices(basis: Basis) -> np.ndarray:
    """(elements, quadrature points, 6, local dofs) strain-displacement matrices."""
    n_elements, n_points = basis.dx.shape
    B = np.zeros((n_elements, n_points, 6, len(basis.basis)))
    for k, function in enumerate(basis.basis):
        g = function[0].grad  # (component, derivative, element, point)
        B[:, :, 0, k] = g[0, 0]
        B[:, :, 1, k] = g[1, 1]
        B[:, :, 2, k] = g[2, 2]
        B[:, :, 3, k] = g[1, 2] + g[2, 1]
        B[:, :, 4, k] = g[0, 2] + g[2, 0]
        B[:, :, 5, k] = g[0, 1] + g[1, 0]
    return B


def assemble_stiffness(basis: Basis, stiffness: np.ndarray, B: np.ndarray | None = None):
    """Global stiffness matrix for element stiffnesses ``stiffness`` (M, 6, 6)."""
    if B is None:
        B = strain_matrices(basis)
    CB = np.einsum("eij,eqjk->eqik", stiffness, B)
    element = np.einsum("eqik,eqil,eq->ekl", B, CB, basis.dx)
    dofs = basis.element_dofs.T
    n = dofs.shape[1]
    rows = np.repeat(dofs, n, axis=1).ravel()
    cols = np.tile(dofs, (1, n)).ravel()
    return sp.csr_matrix((element.ravel(), (rows, cols)), shape=(basis.N, basis.N))


def rigid_motions(basis: Basis) -> np.ndarray:
    """(N, 6) the three translations and three rotations, at every dof."""
    x, y, z = basis.doflocs
    component = np.arange(basis.N) % 3
    motions = np.zeros((basis.N, 6))
    for c in range(3):
        motions[component == c, c] = 1
    # Rotations about x: (0, -z, y); about y: (z, 0, -x); about z: (-y, x, 0).
    rotations = [((1, -z), (2, y)), ((0, z), (2, -x)), ((0, -y), (1, x))]
    for column, pairs in enumerate(rotations, start=3):
        for c, values in pairs:
            motions[component == c, column] = values[component == c]
    return motions


def facet_normals(mesh: MeshTet, facets: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Outward unit normals and areas of boundary facets."""
    corners = mesh.p[:, mesh.facets[:, facets]].transpose(2, 1, 0)  # (F, corner, xyz)
    normal = np.cross(corners[:, 1] - corners[:, 0], corners[:, 2] - corners[:, 0])
    area = np.linalg.norm(normal, axis=1) / 2
    normal = normal / np.maximum(2 * area, 1e-300)[:, None]
    # Outwards: away from the inside of the element the facet belongs to.
    element = mesh.f2t[0, facets]
    inside = mesh.p[:, mesh.t[:, element]].mean(axis=1).T
    flip = np.einsum("ij,ij->i", normal, corners.mean(axis=1) - inside) < 0
    normal[flip] *= -1
    return normal, area


def _facet_points(mesh: MeshTet, facets: np.ndarray, order: int) -> np.ndarray:
    """(F, points) dof points of each facet: its vertices, and edge midpoints for P2.

    Dof d belongs to point d // 3; points are the vertices, then (P2) the edges."""
    vertices = mesh.facets[:, facets].T
    if order == 1:
        return vertices
    return np.hstack([vertices, mesh.nvertices + mesh.f2e[:, facets].T])


def point_constraints(
    basis: Basis, boundaries: Sequence[Boundary], order: int
) -> tuple[np.ndarray, dict[int, np.ndarray]]:
    """Fixed points, and the unit normals held at each sliding point (k, 3)."""
    mesh = basis.mesh
    n_points = basis.N // 3
    fixed = np.zeros(n_points, dtype=bool)
    normals: dict[int, list[np.ndarray]] = {}
    for boundary in boundaries:
        points = _facet_points(mesh, boundary.facets, order)
        if boundary.kind == "fixed" and all(boundary.axes):
            fixed[points.ravel()] = True
        elif boundary.kind == "fixed":
            held_axes = [np.eye(3)[a] for a in range(3) if boundary.axes[a]]
            for p in np.unique(points):
                normals.setdefault(int(p), []).extend(held_axes)
        elif boundary.kind == "sliding":
            normal, area = facet_normals(mesh, boundary.facets)
            weighted = np.repeat((normal * area[:, None])[:, None, :], points.shape[1], axis=1)
            summed = np.zeros((n_points, 3))
            np.add.at(summed, points.ravel(), weighted.reshape(-1, 3))
            for p in np.unique(points):
                length = np.linalg.norm(summed[p])
                if length > 0:
                    normals.setdefault(int(p), []).append(summed[p] / length)
    held = {}
    for p, stack in normals.items():
        if fixed[p]:
            continue
        _, s, vt = np.linalg.svd(np.array(stack))
        held[p] = vt[: int((s > 1e-6).sum())]  # orthonormal held directions
    return fixed, held


def constraint_basis(basis: Basis, boundaries: Sequence[Boundary], order: int):
    """T (N x free): all dofs = T @ free dofs. Columns are the free directions of nodes."""
    fixed, held = point_constraints(basis, boundaries, order)
    rows, cols, values = [], [], []
    column = 0
    for p in range(basis.N // 3):
        if fixed[p]:
            continue
        if p in held:
            _, _, vt = np.linalg.svd(np.vstack([held[p], np.zeros((3 - len(held[p]), 3))]))
            free = vt[len(held[p]) :]  # orthonormal complement of the held directions
        else:
            free = np.eye(3)
        for direction in free:
            for c in range(3):
                if abs(direction[c]) > 1e-15:
                    rows.append(3 * p + c)
                    cols.append(column)
                    values.append(direction[c])
            column += 1
    return sp.csr_matrix((values, (rows, cols)), shape=(basis.N, column))


def add_rigid_links(
    basis: Basis, T: sp.csr_matrix, boundaries: Sequence[Boundary], order: int
) -> tuple[sp.csr_matrix, np.ndarray, np.ndarray]:
    """RBE2 links (pedido 26): the points of each rigid link's facets follow a master node
    (3 translations, 3 rotations), appended as 6 more columns of T per link.

    Returns T, the master force vector (one entry per column of T) and the points of the
    links (whose residuals are the forces the links pass on, not support reactions). A
    point held by a support stays held.
    """
    links = [b for b in boundaries if b.kind == "rigid"]
    if not links:
        return T, np.zeros(T.shape[1]), np.zeros(0, dtype=np.int64)
    mesh = basis.mesh
    xyz = basis.doflocs[:, ::3].T  # (points, 3)
    T = T.tolil()
    columns = T.shape[1]
    master_force = []
    linked = []
    held_points = np.flatnonzero(np.asarray(abs(T).sum(axis=1)).ravel()[::3] == 0)
    held = np.zeros(len(xyz), dtype=bool)
    held[held_points] = True
    blocks = []
    for link in links:
        points = np.unique(_facet_points(mesh, link.facets, order))
        points = points[~held[points]]
        if not len(points):  # all held by supports: nothing for the link to move
            continue
        linked.append(points)
        r = xyz[points] - np.asarray(link.point, dtype=float)
        rows, cols, values = [], [], []
        for k, p in enumerate(points):
            x, y, z = r[k]
            # u = u_m + theta x r
            G = np.array([[1, 0, 0, 0, z, -y], [0, 1, 0, -z, 0, x], [0, 0, 1, y, -x, 0]])
            for c in range(3):
                for j in range(6):
                    if G[c, j] != 0:
                        rows.append(3 * p + c)
                        cols.append(columns + j)
                        values.append(G[c, j])
        blocks.append((points, rows, cols, values))
        master_force += [*np.asarray(link.value, dtype=float), 0.0, 0.0, 0.0]
        columns += 6
    if not blocks:
        return T.tocsr(), np.zeros(T.shape[1]), np.zeros(0, dtype=np.int64)
    T = T.tocsr()
    T.resize((T.shape[0], columns))
    slave_dofs = np.concatenate([(3 * pts[:, None] + np.arange(3)).ravel() for pts, *_ in blocks])
    keep = np.ones(T.shape[0])
    keep[slave_dofs] = 0
    T = sp.diags(keep) @ T  # the linked points lose their own free directions
    extra = sp.csr_matrix(
        (
            np.concatenate([np.asarray(v, float) for *_, v in blocks]),
            (
                np.concatenate([r for _, r, _, _ in blocks]),
                np.concatenate([c for _, _, c, _ in blocks]),
            ),
        ),
        shape=T.shape,
    )
    T = (T + extra).tocsr()
    T = T[:, np.flatnonzero(np.asarray(abs(T).sum(axis=0)).ravel() > 0)]  # drop empty columns
    force = np.zeros(T.shape[1])
    force[-len(master_force) :] = master_force
    return T, force, np.concatenate(linked)


def free_motions(basis: Basis, T: sp.csr_matrix) -> list[str]:
    """Rigid motions of the whole part that the supports allow."""
    motions = rigid_motions(basis)
    # A motion is allowed if the free directions reproduce it exactly (least squares in
    # the columns of T, which are orthonormal except for the rigid links' masters).
    TtT = (T.T @ T).tocsc()
    left = motions - T @ spl.spsolve(TtT, T.T @ motions).reshape(T.shape[1], -1)
    _, s, vt = np.linalg.svd(left, full_matrices=False)
    scale = np.linalg.norm(motions, axis=0).max()
    free = vt[s < 1e-9 * scale * np.sqrt(len(motions))]
    names = []
    for v in free:
        names.append(_MOTIONS[int(np.argmax(np.abs(v)))])
    return names


def load_vector(basis: Basis, boundaries: Sequence[Boundary]) -> tuple[np.ndarray, np.ndarray]:
    """Load vector of the force and pressure conditions, and the total applied force."""
    mesh = basis.mesh
    force = np.zeros(basis.N)
    total = np.zeros(3)

    @LinearForm
    def traction(v, w):
        return w.t[0] * v[0] + w.t[1] * v[1] + w.t[2] * v[2]

    @LinearForm
    def pressure(v, w):
        return -w.p * (w.n[0] * v[0] + w.n[1] * v[1] + w.n[2] * v[2])

    for boundary in boundaries:
        if boundary.kind not in ("force", "pressure"):
            continue
        facet_basis = FacetBasis(mesh, basis.elem, facets=boundary.facets)
        normal, area = facet_normals(mesh, boundary.facets)
        if boundary.kind == "force":
            t = np.asarray(boundary.value, dtype=float) / area.sum()
            values = np.broadcast_to(t[:, None, None], (3, *facet_basis.dx.shape))
            force += traction.assemble(facet_basis, t=values)
            total += np.asarray(boundary.value, dtype=float)
        else:
            p = float(boundary.value)
            force += pressure.assemble(facet_basis, p=p)
            total += -p * (normal * area[:, None]).sum(axis=0)
    return force, total


def element_stress(basis: Basis, stiffness: np.ndarray, B: np.ndarray, u: np.ndarray):
    """(M, 6) volume-mean stress of each element."""
    local = u[basis.element_dofs.T]  # (M, local dofs)
    strain = np.einsum("eqik,ek->eqi", B, local)
    weights = basis.dx / basis.dx.sum(axis=1, keepdims=True)
    mean_strain = np.einsum("eqi,eq->ei", strain, weights)
    return np.einsum("eij,ej->ei", stiffness, mean_strain)


def solve_static(
    mesh: MeshTet,
    stiffness: np.ndarray,
    boundaries: Sequence[Boundary],
    order: int = 2,
) -> StaticResult:
    """Displacements and stresses of ``mesh`` with element stiffnesses (M, 6, 6)."""
    if order not in _ELEMENTS:
        raise SolverError(f"order must be 1 or 2, got {order}")
    stiffness = np.asarray(stiffness, dtype=float)
    if stiffness.shape != (mesh.nelements, 6, 6):
        raise SolverError(
            f"need one 6x6 stiffness per element ({mesh.nelements}), got {stiffness.shape}"
        )
    if not any(b.kind in ("fixed", "sliding") for b in boundaries):
        raise SolverError("the part has no supports")
    basis = Basis(mesh, ElementVector(_ELEMENTS[order]()), intorder=2 * (order - 1))
    B = strain_matrices(basis)
    K = assemble_stiffness(basis, stiffness, B)
    f, applied = load_vector(basis, boundaries)
    T = constraint_basis(basis, boundaries, order)
    T, master_force, linked = add_rigid_links(basis, T, boundaries, order)
    for link in boundaries:
        if link.kind == "rigid":
            applied = applied + np.asarray(link.value, dtype=float)
    if free := free_motions(basis, T):
        raise SolverError("the supports leave the part free to " + ", ".join(free))
    K_free = (T.T @ K @ T).tocsr()
    f_free = T.T @ f + master_force
    notes = []
    if K_free.shape[0] <= DIRECT_LIMIT:
        q = spl.spsolve(K_free.tocsc(), f_free)
        iterations = 0
    else:
        TtT = (T.T @ T).tocsc()
        near_null = spl.spsolve(TtT, T.T @ rigid_motions(basis)).reshape(T.shape[1], -1)
        solver = pyamg.smoothed_aggregation_solver(
            K_free,
            B=near_null,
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
    u = T @ q
    stress = element_stress(basis, stiffness, B, u)
    residual = (K @ u - f).reshape(-1, 3)  # the support reactions, on the held dofs
    residual[linked] = 0  # what the rigid links pass on is not a support reaction
    reaction = residual.sum(axis=0)
    return StaticResult(
        mesh=mesh,
        order=order,
        displacement=u,
        stress=stress,
        reaction=reaction,
        applied=applied,
        iterations=iterations,
        dofs=int(K_free.shape[0]),
        notes=tuple(notes),
    )
