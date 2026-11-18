"""Comparison of the regions with a slicer's G-code, and the fea3d-regions command."""

import zipfile

import numpy as np
import pytest
import trimesh

from fea3d.core.geometry.regions import Region, RegionSettings, segment
from fea3d.core.slicer.compare import compare, main, read_gcode_paths
from fea3d.core.slicer.gcode_paths import read_paths

SETTINGS = RegionSettings(
    layer_height=0.2,
    first_layer_height=0.2,
    wall_loops=2,
    outer_wall_width=0.45,
    inner_wall_width=0.45,
    top_layers=3,
    bottom_layers=3,
)


def box() -> trimesh.Trimesh:
    mesh = trimesh.creation.box(extents=(20, 20, 4))
    mesh.apply_translation((10, 10, 2))
    return mesh


def square(z: float, inset: float) -> list[str]:
    a, b = inset, 20 - inset
    return [
        f"G1 Z{z}",
        f"G1 X{a} Y{a}",
        f"G1 X{b} Y{a} E1",
        f"G1 X{b} Y{b} E1",
        f"G1 X{a} Y{b} E1",
        f"G1 X{a} Y{a} E1",
    ]


def sliced_box() -> list[str]:
    """What a slicer would print: walls, a bottom layer, infill, a top layer and a brim."""
    lines = ["G90", "M83"]
    for z, middle in [(0.2, "Bottom surface"), (2.0, "Sparse infill"), (4.0, "Top surface")]:
        lines += ["; FEATURE: Outer wall", *square(z, 0.2)]
        lines += ["; FEATURE: Inner wall", *square(z, 0.6)]
        lines += [f"; FEATURE: {middle}", "G1 X3 Y10", "G1 X17 Y10 E1"]
    lines += ["; FEATURE: Brim", "G1 Z0.2", "G1 X-3 Y-3", "G1 X23 Y-3 E1"]
    lines += ["; FEATURE: Outer wall", "G1 Z0.2", "G1 X60 Y60", "G1 X80 Y60 E1"]  # another part
    return lines


def test_a_box_matches_its_gcode():
    agreement = compare(segment(box(), SETTINGS), read_paths(sliced_box()), box().bounds)
    assert agreement.overall == pytest.approx(1)
    assert agreement.by_region == pytest.approx(
        {Region.WALL: 1.0, Region.SOLID: 1.0, Region.INFILL: 1.0}
    )
    rows = {row.feature: row for row in agreement.rows}
    assert "Brim" not in rows  # outside the part's bounds
    assert rows["Outer wall"].length == pytest.approx(3 * 4 * 19.6)  # not the other part
    assert rows["Sparse infill"].matched == pytest.approx(1)


def test_wrong_regions_are_counted():
    lines = sliced_box()
    lines[lines.index("; FEATURE: Sparse infill")] = "; FEATURE: Internal solid infill"
    agreement = compare(segment(box(), SETTINGS), read_paths(lines), box().bounds)
    assert agreement.by_region[Region.SOLID] < 1
    assert Region.INFILL not in agreement.by_region
    row = next(r for r in agreement.rows if r.feature == "Internal solid infill")
    assert row.shares[Region.INFILL] == pytest.approx(1)


def write_project_and_gcode(tmp_path):
    gcode = tmp_path / "part.gcode.3mf"
    with zipfile.ZipFile(gcode, "w") as archive:
        archive.writestr("Metadata/plate_1.gcode", "\n".join(sliced_box()))
    return gcode


def test_read_gcode_paths_from_a_sliced_3mf(tmp_path):
    gcode = write_project_and_gcode(tmp_path)
    assert len(read_gcode_paths(gcode)) > 0
    assert len(read_gcode_paths(gcode, plate=1)) > 0
    with pytest.raises(ValueError, match="no G-code for plate 2"):
        read_gcode_paths(gcode, plate=2)
    text = tmp_path / "part.gcode"
    text.write_text("\n".join(sliced_box()))
    assert len(read_gcode_paths(text)) == len(read_gcode_paths(gcode))


def test_command(make_bambu_3mf, tmp_path, capsys):
    project = make_bambu_3mf()
    assert main([str(project)]) == 0
    out = capsys.readouterr().out
    assert "(object 2)" in out
    assert "warning: 1 modifier parts are not applied to the regions yet" in out
    assert " wall " in out
    assert " solid " in out
    assert " infill " in out
    gcode = write_project_and_gcode(tmp_path)
    assert main([str(project), "--gcode", str(gcode)]) == 0
    out = capsys.readouterr().out
    assert "match with the slicer's G-code" in out
    assert main([str(project), "--gcode", str(tmp_path / "none.gcode.3mf")]) == 1
    assert "does not exist" in capsys.readouterr().err
    assert main([str(project), "--object", "9"]) == 1


def test_points_are_sampled_inside_the_bounds():
    paths = read_paths(sliced_box())
    agreement = compare(segment(box(), SETTINGS), paths, np.array([[0, 0, 0], [20, 20, 4]]))
    assert sum(r.length for r in agreement.rows) < paths.lengths.sum()
