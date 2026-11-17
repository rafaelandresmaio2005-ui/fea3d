"""The fea3d-inspect command."""

import json

from fea3d.core.slicer.inspect import main


def test_text_report(sliced_3mf, capsys):
    assert main([str(sliced_3mf)]) == 0
    out = capsys.readouterr().out
    assert "part.gcode.3mf: sliced 3MF" in out
    assert "Printer: Bambu Lab P2S" in out
    assert "Plates: 1 (Metadata/plate_1.gcode), 2 (not sliced)" in out
    assert "markers in Bambu Studio form" in out
    assert "layer change  ;CHANGE_LAYER         2" in out
    assert "line width    ;LINE_WIDTH           4  (0.42 to 0.45 mm)" in out
    assert "line change" not in out
    assert "Layers: 2 (header says 2)" in out
    assert "nozzle_temperature = [220, 220, 220, 220, 220, 220, 220, 220, ... (18 values)]" in out
    assert "Missing" not in out


def test_project_report_lists_overrides(project_3mf, capsys):
    assert main([str(project_3mf)]) == 0
    out = capsys.readouterr().out
    assert "part.3mf: project 3MF" in out
    assert "bracket.stl: 2 part(s), filament 1, plate 1" in out
    assert "modifier_part 'Generic-Cube': wall_loops = 5" in out


def test_all_settings_and_json(sliced_3mf, capsys):
    main([str(sliced_3mf), "--all-settings"])
    out = capsys.readouterr().out
    assert "--all-settings lists them all" not in out
    assert "sparse_infill_density = 15%" in out

    main([str(sliced_3mf), "--json"])
    data = json.loads(capsys.readouterr().out)
    gcode = data["gcode"]["Metadata/plate_1.gcode"]
    assert gcode["dialect"] == "bambu"
    assert gcode["markers"]["CHANGE_LAYER"] == 2
    assert gcode["ranges_mm"]["layer height"] == [0.0075, 0.2]
    assert gcode["missing"] == []


def test_unreadable_file_exits_with_error(tmp_path, capsys):
    assert main([str(tmp_path / "missing.3mf")]) == 1
    assert "does not exist" in capsys.readouterr().err
