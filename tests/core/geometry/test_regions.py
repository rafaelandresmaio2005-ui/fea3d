"""Walls, top/bottom and infill of simple solids, against hand calculation."""

import math

import numpy as np
import pytest
import trimesh

from fea3d.core.geometry.regions import (
    SOLID_MARGIN,
    Region,
    RegionError,
    RegionSettings,
    segment,
)
from fea3d.core.schemas import PrintSettings

SETTINGS = RegionSettings(
    layer_height=0.2,
    first_layer_height=0.2,
    wall_loops=2,
    outer_wall_width=0.45,
    inner_wall_width=0.45,
    top_layers=3,
    bottom_layers=3,
)
SPACING = 0.45 - 0.2 * (1 - math.pi / 4)
WALL = 2 * SPACING  # two loops


def block(x, y, z, offset=(0, 0, 0)) -> trimesh.Trimesh:
    mesh = trimesh.creation.box(extents=(x, y, z))
    mesh.apply_translation(np.array([x, y, z]) / 2 + offset)
    return mesh


def stepped() -> trimesh.Trimesh:
    """20 x 20 x 4 mm with a 10 x 10 x 4 mm block centred on top."""
    return block(20, 20, 4).union(block(10, 10, 4, offset=(5, 5, 4)))


def test_wall_thickness_uses_the_extrusion_spacing():
    assert SETTINGS.wall_thickness(2, 0.2) == pytest.approx(WALL)
    assert SETTINGS.wall_thickness(1, 0.2) == pytest.approx(SPACING)
    assert SETTINGS.wall_thickness(0, 0.2) == 0


def test_box_volumes_match_hand_calculation():
    seg = segment(block(20, 20, 10), SETTINGS)
    assert len(seg.layers) == 50
    core = (20 - 2 * WALL) ** 2
    volumes = seg.volumes()
    assert volumes[Region.WALL] == pytest.approx((400 - core) * 10, rel=1e-6)
    assert volumes[Region.SOLID] == pytest.approx(core * 0.2 * 6, rel=1e-6)
    assert volumes[Region.INFILL] == pytest.approx(core * 0.2 * 44, rel=1e-6)
    assert sum(volumes.values()) == pytest.approx(4000)


def test_classify_points_of_a_box():
    seg = segment(block(20, 20, 10), SETTINGS)
    points = [
        [10, 10, 5],  # centre: infill
        [0.3, 10, 5],  # next to a side: wall
        [10, 10, 0.1],  # first layer: bottom shell
        [10, 10, 0.55],  # third layer: still bottom shell
        [10, 10, 0.65],  # fourth layer: infill
        [10, 10, 9.9],  # last layer: top shell
        [10, 10, 9.5],  # third from the top (9.4-9.6 mm): top shell
        [10, 10, 9.3],  # fourth from the top (9.2-9.4 mm): infill
        [25, 10, 5],  # beside the box
        [10, 10, 10.5],  # above it
        [10, 10, -0.5],  # below it
    ]
    expected = [3, 1, 2, 2, 3, 2, 2, 3, 0, 0, 0]
    assert seg.classify(points).tolist() == expected


def test_layer_of():
    seg = segment(block(20, 20, 10), SETTINGS)
    z = [0.1, 0.2, 0.2001, 9.99, 10.0, 10.1, -1.0]
    assert seg.layer_of(z).tolist() == [0, 0, 1, 49, 49, -1, -1]


def test_first_layer_height():
    settings = RegionSettings(**{**SETTINGS.__dict__, "first_layer_height": 0.3})
    seg = segment(block(20, 20, 1.1), settings)
    assert [round(layer.top, 3) for layer in seg.layers] == [0.3, 0.5, 0.7, 0.9, 1.1]


def test_no_shells():
    settings = RegionSettings(**{**SETTINGS.__dict__, "top_layers": 0, "bottom_layers": 0})
    assert segment(block(20, 20, 10), settings).volumes()[Region.SOLID] == pytest.approx(0)


def test_a_step_makes_a_top_shell_under_it():
    seg = segment(stepped(), SETTINGS)
    # Layer 19 (3.8-4.0 mm) is the top of the lower block around the upper one.
    layer = seg.layers[19]
    upper = 10 * 10
    core = (20 - 2 * WALL) ** 2
    assert layer.area(Region.SOLID) == pytest.approx(core - upper, rel=1e-6)
    assert layer.area(Region.INFILL) == pytest.approx(upper, rel=1e-6)


def test_solid_margin_spreads_into_the_infill():
    plain = segment(stepped(), SETTINGS).layers[19]
    settings = RegionSettings(**{**SETTINGS.__dict__, "solid_margin": 1.0})
    wide = segment(stepped(), settings).layers[19]
    # The solid ring grows 1 mm inwards around the 10 x 10 mm block above.
    assert wide.area(Region.INFILL) == pytest.approx(8 * 8, rel=1e-6)
    assert wide.area(Region.SOLID) - plain.area(Region.SOLID) == pytest.approx(100 - 64, rel=1e-6)


def test_one_wall_on_top_surfaces():
    settings = RegionSettings(**{**SETTINGS.__dict__, "one_wall_on_top": True})
    seg = segment(stepped(), settings)
    one = 400 - (20 - 2 * SPACING) ** 2
    two = 400 - (20 - 2 * WALL) ** 2
    assert seg.layers[10].area(Region.WALL) == pytest.approx(two, rel=1e-6)
    assert seg.layers[19].area(Region.WALL) == pytest.approx(one, rel=1e-6)  # exposed edge
    assert seg.layers[39].area(Region.WALL) == pytest.approx(
        100 - (10 - 2 * SPACING) ** 2, rel=1e-6
    )


def test_small_infill_islands_are_printed_solid():
    thin = block(10, 2.5, 5)  # core 0.87 x 8.37 mm = 7.3 mm^2 per layer
    assert segment(thin, SETTINGS).volumes()[Region.INFILL] > 0
    settings = RegionSettings(**{**SETTINGS.__dict__, "min_sparse_infill_area": 15})
    assert segment(thin, settings).volumes()[Region.INFILL] == pytest.approx(0)


def test_thin_walls_are_all_wall():
    seg = segment(block(20, 1.2, 5), SETTINGS)
    volumes = seg.volumes()
    assert volumes[Region.SOLID] + volumes[Region.INFILL] == pytest.approx(0)
    assert volumes[Region.WALL] == pytest.approx(20 * 1.2 * 5, rel=1e-6)


def test_open_mesh_is_refused():
    box = block(10, 10, 10)
    open_box = trimesh.Trimesh(box.vertices, box.faces[2:], process=False)
    with pytest.raises(RegionError, match="repair it first"):
        segment(open_box, SETTINGS)


def test_settings_from_the_slicer():
    values = {
        "layer_height": "0.2",
        "initial_layer_print_height": "0.25",
        "nozzle_diameter": ["0.4"],
        "wall_loops": "3",
        "line_width": "0.42",
        "outer_wall_line_width": "0",  # 0: the default line width
        "inner_wall_line_width": "110%",  # of the nozzle
        "top_shell_layers": "3",
        "bottom_shell_layers": "0",
        "top_shell_thickness": "1",  # needs 5 layers of 0.2 mm
        "bottom_shell_thickness": "0.5",  # no bottom shell at all: stays 0
        "top_one_wall_type": "all top",
        "minimum_sparse_infill_area": "15",
    }
    settings = RegionSettings.from_slicer(values)
    assert settings == RegionSettings(
        layer_height=0.2,
        first_layer_height=0.25,
        wall_loops=3,
        outer_wall_width=0.42,
        inner_wall_width=pytest.approx(0.44),
        top_layers=5,
        bottom_layers=0,
        one_wall_on_top=True,
        min_sparse_infill_area=15,
        solid_margin=SOLID_MARGIN,
        infill_direction=45.0,
        solid_infill_direction=45.0,
    )
    orca = {**values, "top_one_wall_type": "none", "only_one_wall_top": "1"}
    assert RegionSettings.from_slicer(orca).one_wall_on_top
    with pytest.raises(RegionError, match="'wall_loops'"):
        RegionSettings.from_slicer({k: v for k, v in values.items() if k != "wall_loops"})


def test_settings_from_a_project():
    print_settings = PrintSettings(
        layer_height="0.2 mm",
        line_width="0.42 mm",
        wall_loops=3,
        top_layers=5,
        bottom_layers=4,
        infill_pattern="gyroid",
        infill_density="20 %",
        nozzle_temperature="220 °C",
        bed_temperature="60 °C",
        fan_speed=1.0,
        print_speed="200 mm/s",
    )
    settings = RegionSettings.from_print_settings(print_settings)
    assert (settings.wall_loops, settings.top_layers, settings.bottom_layers) == (3, 5, 4)
    assert settings.outer_wall_width == settings.inner_wall_width == pytest.approx(0.42)


def test_bad_settings():
    with pytest.raises(RegionError):
        RegionSettings(**{**SETTINGS.__dict__, "layer_height": 0})
    with pytest.raises(RegionError):
        RegionSettings(**{**SETTINGS.__dict__, "wall_loops": -1})
