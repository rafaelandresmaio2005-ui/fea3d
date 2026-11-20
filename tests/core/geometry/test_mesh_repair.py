"""Repair of defective meshes, and the warning when the geometry changes."""

import numpy as np
import pytest
import trimesh

from fea3d.core.geometry.mesh_check import check_mesh
from fea3d.core.geometry.mesh_repair import (
    SURFACE_TOLERANCE,
    format_check,
    format_repair,
    main,
    repair_mesh,
    surface_deviation,
)

from .conftest import box, flipped, join, self_crossing


def actions(result) -> list[str]:
    return [step.action for step in result.steps]


def test_valid_mesh_is_left_alone(cube):
    result = repair_mesh(cube)
    assert result.steps == ()
    assert result.deviation is None
    assert not result.geometry_changed
    assert result.warnings == []
    assert np.array_equal(result.mesh.faces, cube.faces)
    assert np.array_equal(result.mesh.vertices, cube.vertices)


def test_input_is_not_changed(cube):
    mesh = flipped(cube, [0])
    faces = mesh.faces.copy()
    repair_mesh(mesh)
    assert np.array_equal(mesh.faces, faces)


def test_flipped_triangles_are_turned(cube):
    result = repair_mesh(flipped(cube, [0, 1, 7]))
    assert actions(result) == ["orient"]
    assert "turned 3 triangles" in result.steps[0].detail
    assert result.after.is_solid
    assert result.after.volume == pytest.approx(1000)
    assert not result.geometry_changed


def test_most_triangles_keep_their_orientation(cube):
    # 10 of 12 inverted: turning the other 2 would leave the cube inside out, so the
    # outward step must turn it back.
    result = repair_mesh(flipped(cube, list(range(10))))
    assert result.after.is_solid
    assert result.after.volume == pytest.approx(1000)


def test_inside_out_body_is_turned(cube):
    result = repair_mesh(flipped(cube))
    assert result.after.volume == pytest.approx(1000)
    assert result.steps[0].detail == "turned 1 of 1 bodies that were inside out"


def test_cavity_stays_a_cavity(with_cavity):
    result = repair_mesh(with_cavity)
    assert result.steps == ()
    # The inner box inside out, i.e. solid: the outer one is still the only outer body.
    result = repair_mesh(join(box(), box(4, offset=(3, 3, 3))))
    assert result.after.is_solid
    assert result.after.volume == pytest.approx(1000)


def test_membrane_between_two_bodies_is_removed(stacked_with_membrane):
    # The defect of the real x_frame_SW_right.stl.
    result = repair_mesh(stacked_with_membrane)
    assert actions(result) == ["clean"]
    assert result.steps[0].detail == "removed 4 triangles cancelling out in pairs"
    assert result.after.is_solid
    assert result.after.bodies == 1
    assert result.after.volume == pytest.approx(2000)
    assert not result.geometry_changed


def test_repeated_and_degenerate_triangles_are_removed(cube):
    vertices = np.concatenate([cube.vertices, [[99, 99, 99]]])
    faces = np.concatenate([cube.faces, cube.faces[:2], [[0, 0, 1]]])
    result = repair_mesh(trimesh.Trimesh(vertices, faces, process=False))
    assert result.steps[0].detail == (
        "removed 1 triangles with a repeated vertex, 2 repeated triangles, 1 unused vertices"
    )
    assert result.after.is_solid
    assert len(result.mesh.faces) == 12


def test_hole_is_filled_and_reported(cube):
    result = repair_mesh(box(skip=("top",)))
    assert actions(result) == ["fill holes"]
    assert result.steps[0].moves_surface
    assert "filled 1 holes with 2 triangles (100 mm² of new surface)" in result.steps[0].detail
    assert result.after.is_solid
    assert result.after.volume == pytest.approx(1000)
    # The new surface is up to half a side away from what the file had.
    assert result.deviation == pytest.approx(5, rel=0.05)
    assert result.geometry_changed
    assert result.warnings[0].startswith("the geometry changed (fill holes)")


def test_round_hole_is_filled():
    cylinder = trimesh.creation.cylinder(radius=5, height=10, sections=32)
    keep = cylinder.face_normals[:, 2] < 0.9
    result = repair_mesh(trimesh.Trimesh(cylinder.vertices, cylinder.faces[keep], process=False))
    assert result.after.is_solid
    assert result.after.volume == pytest.approx(cylinder.volume)


def test_bodies_touching_along_a_side_are_joined(side_by_side):
    result = repair_mesh(side_by_side)
    assert actions(result) == ["separate", "join"]
    assert result.steps[1].detail == "joined 2 bodies into 1"
    assert result.after.is_solid
    assert result.after.bodies == 1
    assert result.after.volume == pytest.approx(2000)
    assert result.deviation == pytest.approx(0, abs=SURFACE_TOLERANCE)
    assert not result.geometry_changed


def test_bodies_touching_along_an_edge_are_separated(edge_to_edge):
    result = repair_mesh(edge_to_edge)
    assert actions(result) == ["separate"]
    assert "along 1 edges" in result.steps[0].detail
    assert result.after.is_solid
    assert result.after.bodies == 2
    assert any("2 separate bodies" in w for w in result.warnings)


def test_bodies_touching_at_a_corner_are_separated():
    result = repair_mesh(join(box(), box(offset=(10, 10, 10))))
    assert "at single vertices" in result.steps[0].detail
    assert result.after.is_solid
    assert result.after.bodies == 2


def test_overlapping_bodies_are_joined(overlapping):
    result = repair_mesh(overlapping)
    assert actions(result) == ["join"]
    assert result.after.is_solid
    assert result.after.bodies == 1
    assert result.after.volume == pytest.approx(2000 - 125)
    # The outer surface is where it was: no warning about the geometry.
    assert result.deviation == pytest.approx(0, abs=SURFACE_TOLERANCE)
    assert result.warnings == []


def test_cavity_survives_joining_bodies(with_cavity):
    mesh = join(with_cavity, box(offset=(5, 5, 5)))
    result = repair_mesh(mesh)
    assert result.after.is_solid
    assert result.after.bodies == 2
    assert result.after.volume == pytest.approx(1000 + 1000 - 125 - 64)


def test_self_crossing_body_is_rebuilt():
    mesh = self_crossing()
    result = repair_mesh(mesh)
    # fTetWild is not deterministic: some runs leave sliver triangles (joined away) or
    # surfaces touching at an edge (separated), tidied up after the rebuild.
    steps = actions(result)
    assert steps[0] == "rebuild"
    assert set(steps[1:]) <= {"separate", "orient", "join"}
    assert result.after.is_solid
    assert result.geometry_changed
    assert "rebuild" in result.warnings[0]


def test_rebuild_can_be_switched_off():
    result = repair_mesh(self_crossing(), rebuild=False)
    assert result.steps == ()
    assert not result.after.is_solid
    assert result.warnings[0].startswith("the mesh is still not a valid solid")


def test_deviation_of_a_moved_surface(cube):
    bigger = box(size=10.5)
    assert surface_deviation(cube, bigger, solid=True) == pytest.approx(np.sqrt(3) * 0.5)
    # Material lost: the original corner is outside the smaller box.
    smaller = box(size=9.0)
    assert surface_deviation(cube, smaller, solid=True) == pytest.approx(np.sqrt(3), rel=1e-6)
    # Without a solid, only the repaired surface's distance from the original counts: the
    # smaller box's far corner is 1 mm from the original sides.
    assert surface_deviation(cube, smaller, solid=False) == pytest.approx(1)


def test_report_text(overlapping, cube):
    text = format_repair("two cubes", repair_mesh(overlapping))
    assert text.splitlines()[0] == "two cubes"
    assert "    - 1 pairs of bodies crossing each other" in text
    assert "  - joined 2 bodies into 1" in text
    assert "after:" in text
    assert format_repair("cube", repair_mesh(cube)).endswith("nothing to repair")
    check = format_check("cube", check_mesh(cube))
    assert check.splitlines() == [
        "cube",
        "  12 triangles, 8 vertices, 1 body",
        "  area 600 mm², volume 1000 mm³",
        "  valid solid",
    ]


def test_command_checks_and_repairs(tmp_path, capsys, stacked_with_membrane):
    path = tmp_path / "part.stl"
    stacked_with_membrane.export(path)
    assert main([str(path)]) == 0
    out = capsys.readouterr().out
    assert "4 triangles cancelling out in pairs" in out
    repaired = tmp_path / "fixed.stl"
    assert main([str(path), "--repair", str(repaired)]) == 0
    out = capsys.readouterr().out
    assert "removed 4 triangles cancelling out in pairs" in out
    assert out.rstrip().endswith(f"written to {repaired}")
    assert check_mesh(trimesh.load(repaired, process=False)).is_solid


def test_command_errors(tmp_path, capsys, cube):
    assert main([str(tmp_path / "missing.stl")]) == 1
    assert "does not exist" in capsys.readouterr().err
    path = tmp_path / "cube.stl"
    cube.export(path)
    assert main([str(path), "--object", "1"]) == 1
    assert "--object only applies to 3MF files" in capsys.readouterr().err


def test_ftetwild_crash_does_not_take_the_app_down(monkeypatch):
    import subprocess
    import sys

    from fea3d.core.geometry import tetwild_worker

    real_run = subprocess.run

    def crashing_run(args, **kwargs):
        # SIGKILL: a crash for the caller, without a macOS crash report each test run.
        crash = "import os, signal; os.kill(os.getpid(), signal.SIGKILL)"
        return real_run([sys.executable, "-c", crash], **kwargs)

    monkeypatch.setattr(tetwild_worker.subprocess, "run", crashing_run)
    result = repair_mesh(self_crossing())
    assert result.steps == ()
    assert "the surface could not be rebuilt: fTetWild crashed (signal 9)" in result.warnings


def test_tet_boundary_points_outwards():
    from fea3d.core.geometry.tetwild_worker import tet_boundary

    nodes = np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0], [0, 0, 1], [1, 1, 1]], dtype=float)
    tets = np.array([[0, 1, 2, 3], [1, 2, 3, 4]])
    tets[1] = tets[1][[0, 2, 1, 3]]  # one of them with negative orientation
    faces = tet_boundary(nodes, tets)
    mesh = trimesh.Trimesh(nodes, faces, process=False)
    assert len(faces) == 6
    assert mesh.volume == pytest.approx(1 / 6 + 1 / 3)
