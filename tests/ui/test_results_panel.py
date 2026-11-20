"""Result maps, cuts, thresholds, probes and critical points (pedido 19). Marked gui."""

import json
import re
from pathlib import Path

import numpy as np
import pytest

pytestmark = pytest.mark.gui

QtWidgets = pytest.importorskip("PySide6.QtWidgets")

from PySide6.QtCore import QSettings  # noqa: E402

from fea3d.compute.pipeline import AnalysisRequest, run_analysis  # noqa: E402
from fea3d.core.schemas.loads import FixedSupport, ForceLoad, LoadCase  # noqa: E402
from fea3d.core.slicer.model3mf import read_3mf  # noqa: E402
from fea3d.ui import results_panel as results_module  # noqa: E402
from fea3d.ui.i18n import TRANSLATIONS, read_ts  # noqa: E402
from fea3d.ui.main_window import MainWindow  # noqa: E402
from fea3d.ui.preferences import Preferences  # noqa: E402

from ..core.slicer.conftest import (  # noqa: E402, F401 (make_bambu_3mf: fixture)
    BAMBU_MODEL_SETTINGS,
    BAMBU_OBJECT_MODEL,
    BAMBU_ROOT_MODEL,
    VARIANT_SETTINGS,
    box_mesh_xml,
    make_bambu_3mf,
    transform_text,
    write_3mf,
)


@pytest.fixture(scope="module")
def app():
    return QtWidgets.QApplication.instance() or QtWidgets.QApplication([])


@pytest.fixture(scope="module")
def results_folder(tmp_path_factory):
    """One finished analysis of the 20 x 10 x 5 mm test box, bent as a cantilever."""
    folder = tmp_path_factory.mktemp("results")
    objects = BAMBU_OBJECT_MODEL.format(
        body=box_mesh_xml(1, (20, 10, 5), offset=(0, 0, 2.5)),
        modifier=box_mesh_xml(5, (4, 4, 4), offset=(0, 0, 2.5)),
    )
    project = write_3mf(
        folder / "box.3mf",
        BAMBU_ROOT_MODEL.format(transform=transform_text(np.eye(4))),
        {
            "3D/Objects/object_2.model": objects,
            "Metadata/project_settings.config": json.dumps(VARIANT_SETTINGS),
            "Metadata/model_settings.config": BAMBU_MODEL_SETTINGS,
        },
    )
    surface = read_3mf(project).objects[0].mesh()
    normals, centres = surface.face_normals, surface.triangles_center
    x0, x1 = surface.bounds[:, 0]
    left = np.flatnonzero((normals[:, 0] < -0.99) & (centres[:, 0] < x0 + 1e-6))
    right = np.flatnonzero((normals[:, 0] > 0.99) & (centres[:, 0] > x1 - 1e-6))
    case = LoadCase(
        name="bend",
        supports=(FixedSupport(name="wall", faces=tuple(left.tolist())),),
        loads=(ForceLoad(name="tip", faces=tuple(right.tolist()), force=(0.0, 0.0, -10.0)),),
    )
    request = AnalysisRequest(
        project_3mf=str(project), object="2", load_case=case, rve_voxels_per_line=1.5
    )
    import os

    previous = os.environ.get("FEA3D_CACHE")
    os.environ["FEA3D_CACHE"] = str(folder / "cache")
    try:
        run_analysis(request, folder / "out")
    finally:
        if previous is None:
            del os.environ["FEA3D_CACHE"]
        else:
            os.environ["FEA3D_CACHE"] = previous
    return folder / "out"


@pytest.fixture
def window(app, tmp_path, results_folder):
    settings = QSettings(str(tmp_path / "fea3d.ini"), QSettings.Format.IniFormat)
    win = MainWindow(settings)
    win.apply_preferences(Preferences(language="en", decimal="point"))
    win.open_results(str(results_folder))
    yield win
    win.close()


def test_results_open_with_the_safety_factor_map(window):
    panel = window.results_panel
    assert window.showing_results
    assert not window.results_dock.isClosed()
    assert panel.field.currentData() == "safety_factor"
    assert "results" in window.view.plotter.actors
    assert panel.summary_label.text().startswith("Safety factor: ")
    assert panel.critical.count() >= 1


@pytest.mark.parametrize("field", list(results_module.FIELDS))
def test_every_map(window, field):
    panel = window.results_panel
    panel.field.setCurrentIndex(panel.field.findData(field))
    shown = panel.shown
    assert shown is not None
    assert shown.n_cells == panel.grid.n_cells
    values = (
        shown.point_data["shown"] if results_module.FIELDS[field][1] else shown.cell_data["shown"]
    )
    assert np.isfinite(values).all()


def test_displacement_in_display_units(window):
    window.apply_preferences(Preferences(language="en").with_unit("length", "in"))
    panel = window.results_panel
    panel.field.setCurrentIndex(panel.field.findData("displacement_magnitude"))
    mm = panel.grid.point_data["displacement_magnitude"].max()
    assert panel.shown.point_data["shown"].max() == pytest.approx(mm / 25.4)


def test_threshold_keeps_the_weak_elements(window):
    panel = window.results_panel
    sf = panel.grid.cell_data["safety_factor"]
    limit = float(np.median(sf))
    panel.threshold.setValue(limit)
    limit = panel.threshold.value()  # the box keeps three decimals
    panel.threshold_box.setChecked(True)
    assert panel.shown.n_cells == int((sf < limit).sum())
    assert (panel.shown.cell_data["safety_factor"] < limit).all()
    panel.field.setCurrentIndex(panel.field.findData("von_mises"))
    assert panel.threshold_label.text() == "Show above"


def test_cut_shows_less(window):
    panel = window.results_panel
    full = panel.shown.n_cells
    panel.cut_axis.setCurrentIndex(0)
    panel.cut_position.setValue(50)
    panel.cut_box.setChecked(True)
    assert 0 < panel.shown.n_cells < full
    # Whole elements that cross the plane are kept: up to one (2 mm, often more) past it.
    assert panel.shown.bounds[1] <= panel.grid.center[0] + 4.0


def test_deformed_shape(window):
    panel = window.results_panel
    before = panel.shown.points.copy()
    panel.scale.setValue(10)
    panel.deformed.setChecked(True)
    moved = panel.shown.points - before
    np.testing.assert_allclose(moved, 10 * panel.grid.point_data["displacement"], atol=1e-9)


def test_probe_by_click_and_critical_points(window):
    panel = window.results_panel
    # A click on the third element of what is shown (the view passes the picked dataset).
    window.view.picked_dataset = panel.shown
    window.pick_triangle(2)
    assert panel.probe.cell == int(panel.shown.cell_data["cell_id"][2])
    assert panel.probe.values["safety_factor"] == pytest.approx(
        panel.grid.cell_data["safety_factor"][panel.probe.cell]
    )
    assert panel.probe_label.text().startswith(f"Element {panel.probe.cell} at (")
    panel.critical.setCurrentRow(0)
    assert "critical" in window.view.plotter.actors
    first = panel.summary["critical_points"][0]
    assert panel.probe.values["safety_factor"] == pytest.approx(first["safety_factor"], rel=0.5)


def test_back_to_the_model(window, make_bambu_3mf):  # noqa: F811
    window.open_project(make_bambu_3mf())
    window.open_results(str(window.results_panel.folder))
    window.results_panel.back_button.click()
    assert not window.showing_results
    assert "results" not in window.view.plotter.actors
    assert "part" in window.view.plotter.actors


def test_every_text_of_the_panel_has_a_portuguese_translation():
    table = read_ts(TRANSLATIONS / "fea3d_pt.ts")
    source = Path(results_module.__file__).read_text(encoding="utf-8")
    for text in re.findall(r'self\.tr\(\s*"([^"]+)"', source):
        text = text.encode().decode("unicode_escape").encode("latin-1").decode("utf-8")
        assert ("ResultsPanel", text) in table, text
