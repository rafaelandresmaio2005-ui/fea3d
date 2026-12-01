"""Several load cases and bolts in the Study panel (pedido 26). Marked gui."""

import numpy as np
import pytest
import trimesh

pytestmark = pytest.mark.gui

QtWidgets = pytest.importorskip("PySide6.QtWidgets")

from fea3d.core.schemas.loads import Bolt  # noqa: E402
from fea3d.ui.conditions import ConditionDialog  # noqa: E402
from fea3d.ui.load_panel import LoadCasePanel  # noqa: E402
from fea3d.ui.preferences import Preferences  # noqa: E402


@pytest.fixture(scope="module")
def app():
    return QtWidgets.QApplication.instance() or QtWidgets.QApplication([])


@pytest.fixture
def panel(app):
    """A ring 20 mm across with a 6 mm hole, 4 mm thick, as the part."""
    panel = LoadCasePanel()
    panel.set_preferences(Preferences(language="en", decimal="point"))
    panel.surface = trimesh.creation.annulus(r_min=3, r_max=10, height=4, sections=48)
    panel.set_object("ring.3mf", 1)
    return panel


def hole_wall(surface) -> np.ndarray:
    r = np.hypot(*surface.triangles_center[:, :2].T)
    return np.flatnonzero((r < 3.5) & (np.abs(surface.face_normals[:, 2]) < 0.1))


def top(surface) -> np.ndarray:
    return np.flatnonzero(surface.face_normals[:, 2] > 0.99)


def test_load_cases_keep_their_own_items(panel):
    assert panel.case_combo.currentText() == "Load case 1"
    panel.add_item("fixed", triangles=top(panel.surface))
    panel.add_item("force", value=(0, 0, -5), triangles=top(panel.surface))
    second = panel.add_case()
    assert panel.case_combo.count() == 2
    assert second.name == "Load case 2"
    assert panel.items == []
    # The other case is incomplete: shown as an issue with its name.
    panel.set_case(0)
    assert panel.problems() == ["Load case 2: Add a support: Supports in the top bar."]
    assert not panel.run_button.isEnabled()
    panel.set_case(1)
    assert panel.rename_case("Heavy")
    assert not panel.rename_case("Load case 1")  # names must differ
    panel.set_case(0)
    copy = panel.add_case(copy=True)
    assert [i.kind for i in copy.items] == ["fixed", "force"]
    assert copy.items[0].uid != panel.cases[0].items[0].uid
    panel.remove_case()  # the copy
    panel.set_case(1)
    panel.remove_case()  # Heavy
    assert [c.name for c in panel.cases] == ["Load case 1"]
    assert panel.problems() == []
    assert [c.name for c in panel.load_cases()] == ["Load case 1"]


def test_a_bolt_with_preload_is_a_load(panel):
    wall = hole_wall(panel.surface)
    hole = panel.hole_of(wall)
    assert hole.diameter == pytest.approx(6, rel=0.02)
    panel.add_item("fixed", triangles=np.flatnonzero(panel.surface.face_normals[:, 2] < -0.99))
    bolt = panel.add_item("bolt", value=(0, 0, 0), preload=200, washer=12, triangles=wall)
    assert panel.problems() == []
    schema = panel.load_case().bolts[0]
    assert isinstance(schema, Bolt)
    assert schema.preload == pytest.approx(200)
    assert schema.washer == pytest.approx(12)
    assert panel.describe(bolt) == "preload 200 N"
    holding = panel.add_item("bolt", holds=True, triangles=wall)
    assert holding.is_support
    assert panel.describe(holding) == "holds"


def test_bolt_dialog(panel):
    dialog = ConditionDialog(panel)
    panel.set_selection(top(panel.surface), 1.0)
    dialog.start("bolt")
    assert not dialog.ok_button.isEnabled()
    assert dialog.hint.text() == "Pick the wall of a round hole."
    panel.set_selection(hole_wall(panel.surface), 1.0)
    dialog.refresh()
    assert dialog.ok_button.isEnabled()
    assert dialog.hole_label.text().startswith("Hole ⌀ 6")
    dialog.vector[2].setValue(-30)
    dialog.preload.setValue(150)
    assert dialog.preview_vector() == pytest.approx([0, 0, -30])
    dialog.accept()
    item = panel.items[-1]
    assert item.kind == "bolt"
    assert item.value == pytest.approx((0, 0, -30))
    assert item.preload == pytest.approx(150)
    dialog.edit(item)
    assert dialog.preload.value() == pytest.approx(150)
    dialog.holds_check.setChecked(True)
    assert dialog.preview_vector() is None
    assert dialog.vector_box.isHidden()
    dialog.cancel()


def write_results(folder, name, sf):
    import pyvista as pv
    import yaml

    folder.mkdir(parents=True, exist_ok=True)
    grid = pv.ImageData(dimensions=(3, 3, 3)).cast_to_unstructured_grid()
    for key in ("safety_factor", "von_mises", "s33", "t13", "t23", "s11", "s22", "t12"):
        grid.cell_data[key] = np.full(grid.n_cells, sf)
    grid.point_data["displacement_magnitude"] = np.zeros(grid.n_points)
    grid.point_data["displacement"] = np.zeros((grid.n_points, 3))
    grid.save(folder / "fields.vtu")
    summary = {
        "load_case": name,
        "safety_factor": {"low": sf, "nominal": sf, "high": sf},
        "max_displacement_mm": 0.1,
        "max_von_mises_mpa": 1.0,
        "critical_points": [],
        "fields_file": "fields.vtu",
    }
    (folder / "results.yaml").write_text(yaml.safe_dump(summary))
    return summary


def test_results_open_on_the_worst_case_and_switch(app, tmp_path):
    import yaml

    from fea3d.ui.results_panel import ResultsPanel

    write_results(tmp_path / "cases" / "01", "Light", 9.0)
    write_results(tmp_path / "cases" / "02", "Heavy", 2.0)
    top = write_results(tmp_path, "Heavy", 2.0)
    top["cases"] = [
        {"name": "Light", "folder": "cases/01", "safety_factor": 9.0},
        {"name": "Heavy", "folder": "cases/02", "safety_factor": 2.0},
    ]
    (tmp_path / "results.yaml").write_text(yaml.safe_dump(top))
    panel = ResultsPanel()
    panel.set_preferences(Preferences(language="en", decimal="point"))
    panel.load(tmp_path)
    assert not panel.case_row.isHidden()
    assert panel.case.currentText() == "Heavy  ·  SF 2.00"
    panel.case.setCurrentIndex(0)
    assert panel.summary["load_case"] == "Light"
    assert panel.folder == tmp_path / "cases" / "01"


def test_level_n2_finds_the_gcode_and_asks_for_it(panel, tmp_path):
    project = tmp_path / "bracket.3mf"
    project.write_bytes(b"x")
    panel.set_object(project, 1)
    assert panel.gcode is None
    panel.add_item("fixed", triangles=top(panel.surface))
    panel.add_item("force", value=(0, 0, -5), triangles=top(panel.surface))
    panel.level.setCurrentIndex(panel.level.findData("n2"))
    assert not panel.size_row.isEnabled()
    assert panel.problems()[0] == "Choose the sliced G-code for N2: G-code… in the panel."
    sliced = tmp_path / "bracket_plate_1.gcode.3mf"
    sliced.write_bytes(b"x")
    assert panel.find_gcode() == sliced
    panel.set_gcode(sliced)
    panel.healing.setChecked(True)
    assert panel.problems() == []
    request = panel.request()
    assert request.level == "n2"
    assert request.gcode == str(sliced)
    assert request.healing
