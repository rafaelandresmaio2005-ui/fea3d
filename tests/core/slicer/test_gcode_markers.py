"""Counting G-code markers in both dialects."""

import pytest

from fea3d.core.slicer.gcode_markers import Dialect, Marker, scan_gcode


def test_bambu_markers(bambu_text):
    report = scan_gcode(bambu_text.splitlines(keepends=True))
    assert report.dialect is Dialect.BAMBU
    assert report.layers == 2
    assert report.count(Marker.FEATURE) == 4
    assert report.count(Marker.WIDTH) == 4
    assert report.count(Marker.HEIGHT) == 3  # repeated inside the layer for ironing
    assert report.features == {"Outer wall": 2, "Sparse infill": 1, "Ironing": 1}
    assert (report.ranges[Marker.Z].low, report.ranges[Marker.Z].high) == (0.2, 0.4)
    assert (report.ranges[Marker.HEIGHT].low, report.ranges[Marker.HEIGHT].high) == (0.0075, 0.2)
    assert (report.ranges[Marker.WIDTH].low, report.ranges[Marker.WIDTH].high) == (0.42, 0.45)
    assert report.generator == "BambuStudio 02.08.04.57"
    assert report.declared_layers == 2
    assert report.missing() == []
    assert report.count(Marker.LAYER_CHANGE, Dialect.ORCA) == 0


def test_orca_markers(orca_text):
    report = scan_gcode(orca_text.splitlines())
    assert report.dialect is Dialect.ORCA
    assert report.layers == 2
    assert report.features == {"Outer wall": 2, "Internal infill": 1}
    assert report.ranges[Marker.WIDTH].high == 0.45
    assert report.generator == "OrcaSlicer 2.3.1"
    assert report.missing() == []


def test_config_block_is_read_and_not_counted_as_markers(bambu_text, orca_text):
    report = scan_gcode(bambu_text.splitlines())
    assert report.config == {
        "layer_height": "0.2",
        "printer_model": "Bambu Lab P2S",
        "wall_loops": "2",
    }
    orca = scan_gcode(orca_text.splitlines())
    assert orca.config["printer_model"] == "Generic Klipper Printer"


def test_mixed_and_unknown_dialects():
    mixed = scan_gcode(["; CHANGE_LAYER", ";TYPE:Outer wall"])
    assert mixed.dialect is Dialect.MIXED
    assert mixed.layers == 1
    assert mixed.count(Marker.FEATURE) == 1

    plain = scan_gcode(["G28", "G1 X10 E1 ; move", "; just a comment"])
    assert plain.dialect is Dialect.UNKNOWN
    assert plain.lines == 3
    assert set(plain.missing()) == set(Marker)


@pytest.mark.parametrize(
    "line",
    ["; LINE_WIDTH: abc", ";WIDTH:", "; Z_HEIGHT: 0.2mm"],
)
def test_unreadable_values_are_counted_not_fatal(line):
    report = scan_gcode([line])
    assert report.bad_values == (1 if line.split(":")[-1].strip() else 0)


def test_windows_line_endings_and_streaming(orca_text):
    lines = (line + "\r\n" for line in orca_text.splitlines())  # a generator, read once
    report = scan_gcode(lines)
    assert report.features["Outer wall"] == 2
    assert report.ranges[Marker.Z].high == 0.4
