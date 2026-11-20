"""Export a static model to CalculiX (.inp) and compare its answer with ours.

CalculiX is GPL, so it is only run as a separate program (``ccx``, or the one named by
``FEA3D_CCX``), never linked. The export writes:

- the P2 points as nodes and each tetrahedron as a C3D10 element (corners 1-4, then the
  midpoints of 1-2, 2-3, 3-1, 1-4, 2-4, 3-4);
- one ``*ELASTIC, TYPE=ANISO`` material per distinct element stiffness (21 constants,
  global axes, engineering shear as in Abaqus);
- fixed points as ``*BOUNDARY``, sliding points as ``*EQUATION`` (n . u = 0);
- the solver's own consistent nodal loads as ``*CLOAD``, so both programs get the same
  forces;
- ``*NODE PRINT`` of the displacements, read back from the .dat file.
"""

import os
import shutil
import subprocess
import tempfile
from collections.abc import Sequence
from pathlib import Path

import numpy as np
from skfem import Basis, ElementTetP2, ElementVector, MeshTet

from fea3d.core.solver.static import Boundary, load_vector, point_constraints

# CalculiX order of the 21 anisotropic constants, as (row, column) of the Voigt matrix
# (11, 22, 33, 23, 13, 12).
_ANISO = [
    (0, 0), (0, 1), (1, 1), (0, 2), (1, 2), (2, 2), (0, 5), (1, 5), (2, 5), (5, 5), (0, 4),
    (1, 4), (2, 4), (5, 4), (4, 4), (0, 3), (1, 3), (2, 3), (5, 3), (4, 3), (3, 3),
]  # fmt: skip
# Midside nodes of C3D10: corners (0-based) of each edge.
_C3D10_EDGES = [(0, 1), (1, 2), (2, 0), (0, 3), (1, 3), (2, 3)]


def calculix_program() -> str | None:
    return os.environ.get("FEA3D_CCX") or shutil.which("ccx")


def _positive(mesh: MeshTet) -> np.ndarray:
    t = mesh.t.T.copy()
    a, b, c, d = (mesh.p[:, t[:, k]].T for k in range(4))
    negative = np.einsum("ij,ij->i", np.cross(b - a, c - a), d - a) < 0
    t[negative] = t[negative][:, [0, 2, 1, 3]]
    return t


def _lines(values: Sequence[float], per_line: int = 8) -> list[str]:
    return [
        ", ".join(f"{v:.10g}" for v in values[i : i + per_line])
        for i in range(0, len(values), per_line)
    ]


def write_inp(
    path: str | Path, mesh: MeshTet, stiffness: np.ndarray, boundaries: Sequence[Boundary]
) -> int:
    """Write the model; returns the number of nodes (the P2 points)."""
    basis = Basis(mesh, ElementVector(ElementTetP2()), intorder=2)
    points = basis.doflocs[:, ::3].T  # point k has dofs 3k, 3k+1, 3k+2
    tets = _positive(mesh)
    # Edge id of each vertex pair, to find the midside point (nvertices + edge).
    n = mesh.nvertices
    edge_keys = np.sort(mesh.edges, axis=0)
    keys = edge_keys[0] * n + edge_keys[1]
    order = np.argsort(keys)
    midside = []
    for i, j in _C3D10_EDGES:
        a, b = np.minimum(tets[:, i], tets[:, j]), np.maximum(tets[:, i], tets[:, j])
        edge = order[np.searchsorted(keys[order], a * n + b)]
        midside.append(n + edge)
    elements = np.column_stack([tets, *midside]) + 1
    rounded = np.round(np.asarray(stiffness, dtype=float), 6)
    materials, material_of = np.unique(
        rounded.reshape(len(rounded), -1), axis=0, return_inverse=True
    )
    f, _ = load_vector(basis, boundaries)
    fixed, held = point_constraints(basis, boundaries, 2)

    out = ["*HEADING", "FEA3D export (pedido 15)", "*NODE, NSET=Nall"]
    out += [f"{k + 1}, {x:.12g}, {y:.12g}, {z:.12g}" for k, (x, y, z) in enumerate(points)]
    for m in range(len(materials)):
        members = np.flatnonzero(material_of.ravel() == m)
        out.append(f"*ELEMENT, TYPE=C3D10, ELSET=E{m + 1}")
        out += [", ".join(str(v) for v in [e + 1, *elements[e]]) for e in members]
    for m, values in enumerate(materials):
        C = values.reshape(6, 6)
        out += [f"*MATERIAL, NAME=M{m + 1}", "*ELASTIC, TYPE=ANISO"]
        out += _lines([C[i, j] for i, j in _ANISO])
        out += [f"*SOLID SECTION, ELSET=E{m + 1}, MATERIAL=M{m + 1}"]
    fixed_points = np.flatnonzero(fixed)
    if len(fixed_points):
        out.append("*BOUNDARY")
        out += [f"{p + 1}, 1, 3" for p in fixed_points]
    equations = []
    for p, directions in held.items():
        for normal in directions:
            dofs = np.argsort(-np.abs(normal))  # the largest term first: CalculiX drops it
            terms = [(d, normal[d]) for d in dofs if abs(normal[d]) > 1e-12]
            equations.append(f"{len(terms)}")
            equations.append(", ".join(f"{p + 1}, {d + 1}, {c:.12g}" for d, c in terms))
    if equations:
        out.append("*EQUATION")
        out += equations
    out += ["*STEP", "*STATIC"]
    loaded = np.flatnonzero(np.abs(f) > 0)
    if len(loaded):
        out.append("*CLOAD")
        out += [f"{d // 3 + 1}, {d % 3 + 1}, {f[d]:.12g}" for d in loaded]
    out += ["*NODE PRINT, NSET=Nall", "U", "*END STEP", ""]
    Path(path).write_text("\n".join(out), encoding="utf-8")
    return len(points)


def read_displacements(dat: str | Path, nodes: int) -> np.ndarray:
    """(nodes, 3) displacements from a CalculiX .dat file."""
    u = np.full((nodes, 3), np.nan)
    reading = False
    for line in Path(dat).read_text(encoding="utf-8", errors="replace").splitlines():
        if "displacements" in line:
            reading = True
            continue
        parts = line.split()
        if reading and len(parts) == 4:
            try:
                u[int(parts[0]) - 1] = [float(v) for v in parts[1:]]
            except ValueError:
                reading = False
    return u


def run_calculix(
    mesh: MeshTet, stiffness: np.ndarray, boundaries: Sequence[Boundary], timeout: float = 600
) -> np.ndarray | None:
    """Displacements (points, 3) computed by CalculiX, or None when it is not installed."""
    program = calculix_program()
    if program is None:
        return None
    with tempfile.TemporaryDirectory(prefix="fea3d-ccx-") as folder:
        nodes = write_inp(Path(folder) / "job.inp", mesh, stiffness, boundaries)
        subprocess.run(
            [program, "-i", "job"], cwd=folder, capture_output=True, check=True, timeout=timeout
        )
        return read_displacements(Path(folder) / "job.dat", nodes)
