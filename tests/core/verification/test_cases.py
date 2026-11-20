"""Regression tests of the verification cases (pedido 15) and the CalculiX export."""

import numpy as np
import pytest
from skfem import MeshTet

from fea3d.core.materials.elasticity import stiffness_matrix
from fea3d.core.solver.static import Boundary, solve_static
from fea3d.core.verification.calculix import (
    calculix_program,
    read_displacements,
    run_calculix,
    write_inp,
)
from fea3d.core.verification.cantilever import EXAMPLE_PLA
from fea3d.core.verification.cases import plate_with_hole, thick_cylinder

PLA = stiffness_matrix(EXAMPLE_PLA)


def test_plate_with_hole():
    comparison = plate_with_hole()
    # Measured 20 Nov 2026: 31.44 MPa against 30.94 (Heywood, itself within ~1 %).
    assert comparison.error < 0.03
    assert comparison.computed == pytest.approx(31.44, rel=0.01)


def test_thick_cylinder():
    hoop, displacement = thick_cylinder()
    # Measured 20 Nov 2026: 0.30 % and 0.16 %, both falling as the mesh is refined.
    assert hoop.error < 0.01
    assert displacement.error < 0.005


def beam(divisions=(4, 1, 1)):
    mesh = MeshTet.init_tensor(
        *[np.linspace(0, s, n + 1) for s, n in zip((40, 10, 10), divisions, strict=True)]
    )
    facets = mesh.boundary_facets()
    x, y, _z = mesh.p[:, mesh.facets[:, facets]].mean(axis=1)
    conditions = [
        Boundary("fixed", facets[x < 1e-9]),
        Boundary("sliding", facets[y < 1e-9]),
        Boundary("force", facets[x > 40 - 1e-9], np.array([0, 0, -50.0])),
    ]
    return mesh, np.broadcast_to(PLA, (mesh.nelements, 6, 6)), conditions


def test_inp_file(tmp_path):
    mesh, stiffness, conditions = beam()
    path = tmp_path / "beam.inp"
    nodes = write_inp(path, mesh, stiffness, conditions)
    text = path.read_text()
    assert nodes == mesh.nvertices + mesh.nedges
    assert text.count("\n") > nodes
    lines = text.splitlines()
    # C3D10: corner nodes, then the midpoints of 1-2, 2-3, 3-1, 1-4, 2-4, 3-4.
    node_lines = lines[
        lines.index("*NODE, NSET=Nall") + 1 : lines.index("*NODE, NSET=Nall") + 1 + nodes
    ]
    xyz = np.array([[float(v) for v in line.split(",")[1:]] for line in node_lines])
    start = next(i for i, line in enumerate(lines) if line.startswith("*ELEMENT"))
    element = [int(v) - 1 for v in lines[start + 1].split(",")[1:]]
    corners = xyz[element[:4]]
    a, b, c, d = corners
    assert np.cross(b - a, c - a) @ (d - a) > 0  # positive orientation
    for k, (i, j) in enumerate([(0, 1), (1, 2), (2, 0), (0, 3), (1, 3), (2, 3)]):
        np.testing.assert_allclose(xyz[element[4 + k]], (corners[i] + corners[j]) / 2)
    # One material with 21 constants (8 + 8 + 5).
    assert text.count("*MATERIAL") == 1
    i = lines.index("*ELASTIC, TYPE=ANISO")
    assert [len(lines[i + k].split(",")) for k in (1, 2, 3)] == [8, 8, 5]
    # The nodal loads add up to the force.
    j = lines.index("*CLOAD")
    k = lines.index("*NODE PRINT, NSET=Nall")
    loads = np.zeros(3)
    for line in lines[j + 1 : k]:
        _, dof, value = line.split(",")
        loads[int(dof) - 1] += float(value)
    np.testing.assert_allclose(loads, [0, 0, -50], atol=1e-9)
    assert "*EQUATION" in text
    assert "*BOUNDARY" in text


def test_read_displacements(tmp_path):
    dat = tmp_path / "job.dat"
    dat.write_text(
        "\n displacements (vx,vy,vz) for set NALL and time  0.1000000E+01\n\n"
        "         1  1.000000E-03 -2.000000E-03  0.000000E+00\n"
        "         3  0.000000E+00  0.000000E+00 -5.000000E-02\n"
    )
    u = read_displacements(dat, 3)
    np.testing.assert_allclose(u[0], [1e-3, -2e-3, 0])
    assert np.isnan(u[1]).all()
    np.testing.assert_allclose(u[2], [0, 0, -0.05])


@pytest.mark.skipif(calculix_program() is None, reason="CalculiX (ccx) is not installed")
def test_calculix_gives_the_same_displacements():
    mesh, stiffness, conditions = beam(divisions=(8, 2, 2))
    ours = solve_static(mesh, stiffness, conditions).displacement.reshape(-1, 3)
    theirs = run_calculix(mesh, stiffness, conditions)
    scale = np.abs(ours).max()
    assert np.nanmax(np.abs(theirs - ours)) / scale < 1e-3
