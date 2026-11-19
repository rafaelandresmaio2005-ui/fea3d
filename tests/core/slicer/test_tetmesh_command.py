"""The fea3d-tetmesh command on a project 3MF."""

import meshio

from fea3d.core.geometry.tetmesh import main


def test_command_writes_the_vtk_file(make_bambu_3mf, tmp_path, capsys):
    project = make_bambu_3mf()
    target = tmp_path / "part.vtu"
    assert main([str(project), "--size", "2", "-o", str(target)]) == 0
    out = capsys.readouterr().out
    assert out.startswith("bracket.stl (object 2)\n")
    assert "valid mesh" in out
    assert out.rstrip().endswith(f"written to {target}")
    assert "axis_1" in meshio.read(target).cell_data


def test_command_errors(make_bambu_3mf, capsys):
    project = make_bambu_3mf()
    assert main([str(project), "--size", "0"]) == 1
    assert "--size must be positive" in capsys.readouterr().err
    assert main([str(project), "--object", "9"]) == 1
    assert "no object 9" in capsys.readouterr().err
