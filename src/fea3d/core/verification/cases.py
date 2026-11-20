"""Verification cases with analytical solutions: plate with a hole and thick cylinder.

Both are solved by the static solver of pedido 13 on gmsh meshes (gmsh is used here only,
for verification) and compared with:

- **plate with a hole** under tension (plane stress, thin plate): the stress concentration
  at the edge of the hole, from Heywood's fit for a finite-width plate,
  Kt_net = 2 + (1 - d/W)^3 (within about 1 % of Howland's exact values for d/W <= 0.5);
- **thick cylinder** under internal pressure, plane strain (Lamé):

      sigma_theta(r) = p a^2 / (b^2 - a^2) (1 + b^2 / r^2),
      u(r) = (1 + nu) p a^2 / (E (b^2 - a^2)) ((1 - 2 nu) r + b^2 / r).

The cantilever is in :mod:`.cantilever`. ``python -m fea3d.core.verification`` prints
all three.
"""

import math
from dataclasses import dataclass

import numpy as np
from skfem import Basis, ElementTetP2, ElementVector, MeshTet

from fea3d.core.materials.elasticity import isotropic, stiffness_matrix
from fea3d.core.solver.static import Boundary, StaticResult, solve_static, strain_matrices


@dataclass(frozen=True)
class Comparison:
    case: str
    quantity: str
    computed: float
    expected: float

    @property
    def error(self) -> float:
        return abs(self.computed - self.expected) / abs(self.expected)


def _gmsh_mesh(build) -> MeshTet:
    """Run ``build(gmsh)`` in a fresh gmsh model and return the linear tetrahedra."""
    import gmsh

    gmsh.initialize(interruptible=False)
    try:
        gmsh.option.setNumber("General.Terminal", 0)
        gmsh.model.add("case")
        build(gmsh)
        gmsh.model.mesh.generate(3)
        tags, coords, _ = gmsh.model.mesh.getNodes()
        types, _, nodes = gmsh.model.mesh.getElements(dim=3)
        tets = np.asarray(nodes[list(types).index(4)], dtype=np.int64).reshape(-1, 4)
    finally:
        gmsh.finalize()
    index = np.full(int(tags.max()) + 1, -1)
    index[tags] = np.arange(len(tags))
    points = coords.reshape(-1, 3)
    used = np.unique(index[tets])
    remap = np.full(len(tags), -1)
    remap[used] = np.arange(len(used))
    return MeshTet(points[used].T.copy(), remap[index[tets]].T.copy())


def stress_at(result: StaticResult, stiffness: np.ndarray, points: np.ndarray) -> np.ndarray:
    """(P, 6) stress at ``points`` from the P2 field of the element that holds each one."""
    mesh = result.mesh
    finder = mesh.element_finder()
    elements = finder(*np.asarray(points, dtype=float).T)
    out = np.empty((len(points), 6))
    for k, (point, element) in enumerate(zip(points, elements, strict=True)):
        corners = mesh.p[:, mesh.t[:, element]]
        # Reference coordinates of the point in its (straight) tetrahedron.
        J = corners[:, 1:] - corners[:, :1]
        reference = np.linalg.solve(J, point - corners[:, 0])
        basis = Basis(
            mesh,
            ElementVector(ElementTetP2()),
            quadrature=(reference[:, None], np.ones(1)),
            elements=np.array([element]),
        )
        B = strain_matrices(basis)[0, 0]
        u = result.displacement[basis.element_dofs[:, 0]]
        out[k] = stiffness[element] @ (B @ u)
    return out


def _faces(mesh: MeshTet, where) -> np.ndarray:
    facets = mesh.boundary_facets()
    x, y, z = mesh.p[:, mesh.facets[:, facets]].mean(axis=1)
    return facets[where(x, y, z)]


def plate_with_hole(
    length: float = 120.0,
    width: float = 60.0,
    diameter: float = 10.0,
    thickness: float = 2.0,
    stress: float = 10.0,
    size_hole: float = 0.4,
    size_far: float = 4.0,
) -> Comparison:
    """Quarter plate (symmetry on x = 0 and y = 0), tension along x."""
    E, nu = 2000.0, 0.3
    r = diameter / 2

    def build(gmsh):
        occ = gmsh.model.occ
        plate = occ.addBox(0, 0, 0, length / 2, width / 2, thickness)
        hole = occ.addCylinder(0, 0, -1, 0, 0, thickness + 2, r)
        occ.cut([(3, plate)], [(3, hole)])
        occ.synchronize()
        field = gmsh.model.mesh.field
        distance = field.add("Distance")
        curves = [c[1] for c in gmsh.model.getEntities(1)]
        near = [
            c
            for c in curves
            if abs(np.linalg.norm(gmsh.model.occ.getCenterOfMass(1, c)[:2]) - 2 * r / math.pi) < r
        ]
        field.setNumbers(distance, "CurvesList", near or curves)
        threshold = field.add("Threshold")
        field.setNumber(threshold, "InField", distance)
        field.setNumber(threshold, "SizeMin", size_hole)
        field.setNumber(threshold, "SizeMax", size_far)
        field.setNumber(threshold, "DistMin", r / 2)
        field.setNumber(threshold, "DistMax", 4 * r)
        field.setAsBackgroundMesh(threshold)
        gmsh.option.setNumber("Mesh.MeshSizeExtendFromBoundary", 0)

    mesh = _gmsh_mesh(build)
    C = stiffness_matrix(isotropic(E, nu))
    stiffness = np.broadcast_to(C, (mesh.nelements, 6, 6))
    end = length / 2
    tol = 1e-6
    conditions = [
        Boundary("sliding", _faces(mesh, lambda x, y, z: x < tol)),
        Boundary("sliding", _faces(mesh, lambda x, y, z: y < tol)),
        Boundary("sliding", _faces(mesh, lambda x, y, z: z < tol)),
        Boundary(
            "force",
            _faces(mesh, lambda x, y, z: x > end - tol),
            np.array([stress * width / 2 * thickness, 0, 0]),
        ),
    ]
    result = solve_static(mesh, stiffness, conditions)
    # Edge of the hole on the symmetry plane x = 0, mid-thickness.
    peak = stress_at(result, stiffness, np.array([[1e-6, r + 1e-6, thickness / 2]]))[0, 0]
    ratio = diameter / width
    net = stress / (1 - ratio)
    expected = (2 + (1 - ratio) ** 3) * net
    return Comparison("plate with hole", "peak stress at the hole (MPa)", peak, expected)


def thick_cylinder(
    inner: float = 10.0, outer: float = 20.0, pressure: float = 5.0, size: float = 1.0
) -> list[Comparison]:
    """Quarter ring, plane strain (sliding top and bottom), internal pressure."""
    E, nu = 2000.0, 0.3
    height = 4.0

    def build(gmsh):
        occ = gmsh.model.occ
        ring = occ.addCylinder(0, 0, 0, 0, 0, height, outer, angle=math.pi / 2)
        core = occ.addCylinder(0, 0, -1, 0, 0, height + 2, inner, angle=math.pi / 2)
        occ.cut([(3, ring)], [(3, core)])
        occ.synchronize()
        gmsh.option.setNumber("Mesh.MeshSizeMax", size)

    mesh = _gmsh_mesh(build)
    C = stiffness_matrix(isotropic(E, nu))
    stiffness = np.broadcast_to(C, (mesh.nelements, 6, 6))
    tol = 1e-6
    radius = lambda x, y: np.hypot(x, y)  # noqa: E731
    conditions = [
        Boundary("sliding", _faces(mesh, lambda x, y, z: x < tol)),
        Boundary("sliding", _faces(mesh, lambda x, y, z: y < tol)),
        Boundary("sliding", _faces(mesh, lambda x, y, z: z < tol)),
        Boundary("sliding", _faces(mesh, lambda x, y, z: z > height - tol)),
        Boundary(
            "pressure",
            _faces(mesh, lambda x, y, z: radius(x, y) < inner + 0.3 * size),
            pressure,
        ),
    ]
    result = solve_static(mesh, stiffness, conditions)
    a2, b2 = inner**2, outer**2
    # Mid-radius at 45 degrees, mid-height: away from the faceted surfaces.
    r = (inner + outer) / 2
    point = np.array([[r / math.sqrt(2), r / math.sqrt(2), height / 2]])
    s = stress_at(result, stiffness, point)[0]
    hoop = (s[0] + s[1]) / 2 - s[5]  # sigma_theta at 45 degrees
    expected_hoop = pressure * a2 / (b2 - a2) * (1 + b2 / r**2)
    u = result.nodal_displacement
    p = mesh.p.T
    on_x = (np.abs(p[:, 1]) < tol) & (np.abs(p[:, 2] - height / 2) < height / 2 + tol)
    inner_nodes = on_x & (np.abs(radius(p[:, 0], p[:, 1]) - inner) < 1e-3)
    computed_u = float(u[inner_nodes, 0].mean())
    expected_u = (1 + nu) * pressure * a2 / (E * (b2 - a2)) * ((1 - 2 * nu) * inner + b2 / inner)
    return [
        Comparison("thick cylinder", "hoop stress at mid-radius (MPa)", hoop, expected_hoop),
        Comparison("thick cylinder", "inner radial displacement (mm)", computed_u, expected_u),
    ]
