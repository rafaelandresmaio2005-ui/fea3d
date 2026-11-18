"""Reading 3MF geometry and settings into the pedido 02 schemas."""

import numpy as np
import pytest

from fea3d.core.slicer import model3mf
from fea3d.core.slicer.archive import SlicerFileError
from fea3d.core.slicer.model3mf import main, read_3mf
from fea3d.core.slicer.model_settings import PartKind
from fea3d.core.slicer.settings import SettingsError


def _rotation_z(degrees: float, translation=(0.0, 0.0, 0.0)) -> np.ndarray:
    c, s = np.cos(np.radians(degrees)), np.sin(np.radians(degrees))
    matrix = np.eye(4)
    matrix[:2, :2] = [[c, -s], [s, c]]
    matrix[:3, 3] = translation
    return matrix


def test_bambu_project(make_bambu_3mf):
    model = read_3mf(make_bambu_3mf(_rotation_z(90, (128, 128, 0))))
    assert model.warnings == []
    assert model.model_metadata["Application"] == "BambuStudio-02.08.04.57"
    assert model.model_metadata["Title"] == "Bracket"
    assert model.unread_entries == ["Metadata/plate_1.png"]
    assert [p.index for p in model.plates] == [1]

    (obj,) = model.objects
    assert (obj.id, obj.name, obj.filament, obj.plates) == (2, "bracket.stl", 2, (1,))
    assert [(p.name, p.kind) for p in obj.parts] == [
        ("bracket.stl", PartKind.NORMAL),
        ("Generic-Cube", PartKind.MODIFIER),
    ]
    assert obj.solids == obj.parts[:1]
    assert obj.modifiers == obj.parts[1:]

    body = obj.mesh()
    assert len(body.faces) == 12
    assert body.is_watertight
    assert body.volume == pytest.approx(20 * 10 * 5)
    # The 20 mm side (object X) lies along bed Y after the 90 deg turn.
    np.testing.assert_allclose(body.bounds, [[123, 118, 0], [133, 138, 5]], atol=1e-5)
    # The modifier sits 5 mm along object X, i.e. +5 mm in bed Y.
    np.testing.assert_allclose(obj.modifiers[0].mesh.centroid, [128, 133, 2.5], atol=1e-5)

    assert obj.orientation.rz == pytest.approx(90)
    assert (obj.orientation.rx, obj.orientation.ry) == (0, 0)
    assert obj.scale == pytest.approx((1, 1, 1))


def test_bambu_project_settings(make_bambu_3mf):
    model = read_3mf(make_bambu_3mf())
    obj = model.object("bracket.stl")
    assert model.object(2) is obj
    assert model.settings.variant == "Direct Drive High Flow"

    values = model.settings_for(obj)
    assert values["sparse_infill_density"] == "40%"  # object override
    assert values["filament_type"] == "PETG"  # the object's filament slot
    assert values["some_future_setting"] == ["a", "b", "c"]  # unknown keys are kept

    body = model.print_settings(obj)
    assert body.infill_density == pytest.approx(0.4)
    assert body.nozzle_temperature == 260
    assert body.print_speed == 300
    assert body.wall_loops == 2
    assert model.print_settings(obj, obj.modifiers[0]).wall_loops == 5


def test_orientation_of_a_tilted_and_scaled_object(make_bambu_3mf):
    tilt = np.eye(4)
    tilt[:3, :3] = [[1, 0, 0], [0, 0, -1], [0, 1, 0]]  # 90 deg about X
    turn = _rotation_z(30)
    scale = np.diag([2.0, 2.0, 2.0, 1.0])
    obj = read_3mf(make_bambu_3mf(turn @ tilt @ scale)).objects[0]
    assert (obj.orientation.rx, obj.orientation.ry, obj.orientation.rz) == pytest.approx(
        (90, 0, 30)
    )
    assert obj.scale == pytest.approx((2, 2, 2))
    assert obj.mesh().volume == pytest.approx(8 * 1000)


def test_mirrored_object_is_reported(make_bambu_3mf):
    model = read_3mf(make_bambu_3mf(np.diag([-1.0, 1.0, 1.0, 1.0])))
    assert model.warnings == ["bracket.stl: mirrored on the bed"]
    assert model.objects[0].scale == pytest.approx((-1, 1, 1))
    assert model.objects[0].orientation.rz == 0


def test_features_not_applied_yet_are_reported(make_bambu_3mf):
    path = make_bambu_3mf(extra={"Metadata/layer_config_ranges.xml": "<objects/>"})
    assert read_3mf(path).warnings == [
        "height range modifiers (Metadata/layer_config_ranges.xml) are not applied yet"
    ]


def test_plain_3mf_from_cad(plain_3mf):
    model = read_3mf(plain_3mf)
    (obj,) = model.objects
    assert (obj.name, obj.filament, obj.plates) == ("Plate", 1, ())
    assert obj.mesh().volume == pytest.approx(30 * 20 * 10)
    assert model.settings.raw == {}
    with pytest.raises(SettingsError, match="no 'curr_bed_type'"):
        model.print_settings(obj)


def test_non_ascii_path(make_bambu_3mf):
    model = read_3mf(make_bambu_3mf(name="peça com ç e espaços.3mf"))
    assert len(model.objects[0].parts) == 2


def test_fast_and_public_lib3mf_reads_agree(make_bambu_3mf, monkeypatch):
    fast = read_3mf(make_bambu_3mf()).objects[0].parts[0].mesh

    def broken(*args, **kwargs):
        raise AttributeError("binding changed")

    monkeypatch.setattr(model3mf, "_buffer", broken)
    slow = read_3mf(make_bambu_3mf(name="again.3mf")).objects[0].parts[0].mesh
    np.testing.assert_array_equal(fast.vertices, slow.vertices)
    np.testing.assert_array_equal(fast.faces, slow.faces)


def test_errors(tmp_path, make_zip, orca_gcode):
    with pytest.raises(SlicerFileError, match="does not exist"):
        read_3mf(tmp_path / "missing.3mf")
    with pytest.raises(SlicerFileError, match="not a zip"):
        read_3mf(orca_gcode)
    with pytest.raises(SlicerFileError, match="not a 3MF"):
        read_3mf(make_zip("photos.3mf", {"a.jpg": b"x"}))
    broken = make_zip("broken.3mf", {"3D/3dmodel.model": "<model"})
    with pytest.raises(SlicerFileError, match="lib3mf cannot read"):
        read_3mf(broken)
    model = make_zip(
        "nosettings.3mf",
        {"3D/3dmodel.model": "<model/>", "Metadata/model_settings.config": "<config"},
    )
    with pytest.raises(SlicerFileError, match="not valid XML"):
        read_3mf(model)


def test_command(make_bambu_3mf, capsys, tmp_path):
    assert main([str(make_bambu_3mf())]) == 0
    out = capsys.readouterr().out
    assert "bracket.3mf: 1 object(s)" in out
    assert "Nozzle variant: Direct Drive High Flow" in out
    assert "Object 2: bracket.stl" in out
    assert "filament 2, plate(s) 1" in out
    assert "normal_part 'bracket.stl': 12 triangles, closed, 1000.0 mm³" in out
    assert "modifier_part 'Generic-Cube': 12 triangles" in out
    assert "settings in 'Generic-Cube': layer_height: 0.2 mm, line_width: 0.42 mm, " in out
    assert "wall_loops: 5" in out
    assert "Warnings" not in out

    assert main([str(tmp_path / "nothing.3mf")]) == 1
    assert "does not exist" in capsys.readouterr().err


def test_fea3d_mesh_reads_3mf_objects(make_bambu_3mf, tmp_path, capsys):
    from fea3d.core.geometry.mesh_repair import main as mesh_main

    path = make_bambu_3mf()
    assert mesh_main([str(path)]) == 0
    out = capsys.readouterr().out
    assert "(object 2)" in out
    assert "valid solid" in out
    assert "10 triangles" not in out  # the modifier is not part of the solid
    target = tmp_path / "part.stl"
    assert mesh_main([str(path), "--object", "2", "--repair", str(target)]) == 0
    assert "nothing to repair" in capsys.readouterr().out
    assert target.exists()
    assert mesh_main([str(path), "--object", "9"]) == 1
    assert "no object 9" in capsys.readouterr().err
