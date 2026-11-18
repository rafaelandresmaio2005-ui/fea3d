"""Extrusion paths of G-code: straight moves, arcs, E modes and line types."""

import math

import numpy as np
import pytest

from fea3d.core.slicer.gcode_paths import read_paths

BAMBU = """\
G90
M83 ; relative E
G1 Z.2 F600
G1 X0 Y0 F30000 ; travel
; FEATURE: Outer wall
G1 X10 Y0 E.5
G1 X10 Y10 E.5
G1 X10 Y10 E.2 ; extrusion without a move: not a line
G1 X12 Y10 E-.8 ; retraction while moving: not a line
; FEATURE: Sparse infill
G1 X0 Y0 E.1
G2 X0 Y0 I5 J0 E1 ; full circle, clockwise, radius 5
"""


def test_straight_moves_and_features():
    paths = read_paths(BAMBU.splitlines())
    lengths = paths.total_length()
    assert lengths["Outer wall"] == pytest.approx(20)
    assert set(paths.feature_names) == {"(none)", "Outer wall", "Sparse infill"}
    assert np.all(paths.starts[:, 2] == pytest.approx(0.2))


def test_full_circle_arc():
    lengths = read_paths(BAMBU.splitlines()).total_length()
    # 2 pi r with 10-degree chords, plus the diagonal back to the origin.
    chords = 36 * 2 * 5 * math.sin(math.radians(5))
    assert lengths["Sparse infill"] == pytest.approx(math.hypot(12, 10) + chords)


@pytest.mark.parametrize(("command", "y_sign"), [("G2", -1), ("G3", 1)])
def test_half_circle_direction(command, y_sign):
    # From (10, 0) to (-10, 0) around the origin: G2 (clockwise) passes y < 0.
    paths = read_paths(["M83", "G1 X10 Y0", f"{command} X-10 Y0 I-10 J0 E1"])
    assert paths.total_length()["(none)"] == pytest.approx(math.pi * 10, rel=0.01)
    middle = paths.ends[len(paths) // 2 - 1]
    assert np.sign(middle[1]) == y_sign


def test_absolute_extrusion():
    gcode = ["M82", "G92 E0", ";TYPE:Inner wall", "G1 X5 Y0 E1", "G1 X5 Y5 E1", "G1 X0 Y5 E1.5"]
    lengths = read_paths(gcode).total_length()
    assert lengths["Inner wall"] == pytest.approx(10)  # the move with E 1 -> 1 does not count


def test_sample_points():
    paths = read_paths(["M83", "; FEATURE: Outer wall", "G1 X10 Y0 E1"])
    points, features, weights = paths.sample(spacing=2.5)
    assert points[:, 0].tolist() == pytest.approx([1.25, 3.75, 6.25, 8.75])
    assert weights.sum() == pytest.approx(10)
    assert set(features.tolist()) == {paths.feature_names.index("Outer wall")}


def test_empty_gcode():
    paths = read_paths(["; nothing", "", "M104 S200"])
    assert len(paths) == 0
    assert paths.sample()[0].shape == (0, 3)
