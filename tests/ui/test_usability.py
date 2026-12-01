"""Fixes after using the app like a user (30 Nov 2026): progress by Calculate, side panels
that cannot be squeezed to a strip, a plate that does not hide the part from below,
Alt+click for the flat part of a face, and a critical point that can always be seen.

Marked gui.
"""

import numpy as np
import pytest

pytestmark = pytest.mark.gui

QtWidgets = pytest.importorskip("PySide6.QtWidgets")

from PySide6.QtCore import QCoreApplication, QSettings  # noqa: E402

from fea3d.ui import main_window as main_window_module  # noqa: E402
from fea3d.ui.main_window import MainWindow  # noqa: E402
from fea3d.ui.preferences import Preferences  # noqa: E402

from ..core.slicer.conftest import make_bambu_3mf  # noqa: E402, F401 (fixture)


@pytest.fixture(scope="module")
def app():
    return QtWidgets.QApplication.instance() or QtWidgets.QApplication([])


@pytest.fixture
def window(app, tmp_path, make_bambu_3mf, monkeypatch):  # noqa: F811
    monkeypatch.setenv("FEA3D_CACHE", str(tmp_path / "cache"))
    settings = QSettings(str(tmp_path / "fea3d.ini"), QSettings.Format.IniFormat)
    settings.setValue("tutorial/done", True)
    win = MainWindow(settings)
    win.apply_preferences(Preferences(language="en", decimal="point"))
    assert win.open_project(make_bambu_3mf())
    win.load_panel.results_root = tmp_path / "results"
    win.load_panel.rve_voxels_per_line = 1.5
    yield win
    if win.load_panel.job is not None:
        win.load_panel.job.cancel()
    win.close()


def facing(window, direction) -> int:
    normals = window.surface.mesh.face_normals
    return int(np.flatnonzero(normals @ np.asarray(direction, float) > 0.99)[0])


def test_progress_shows_by_calculate(window):
    panel = window.load_panel
    window.pick_triangle(facing(window, [-1, 0, 0]))
    panel.add_item("fixed")
    window.pick_triangle(facing(window, [1, 0, 0]))
    panel.add_item("force", value=(0, 0, -10))
    assert not any(action.isVisible() for action in window.job_actions)
    assert panel.run()
    assert all(action.isVisible() for action in window.job_actions)
    assert window.top_status.text() == panel.status.text()
    panel.cancel()
    assert not any(action.isVisible() for action in window.job_actions)


def test_side_panels_cannot_be_squeezed(app, tmp_path):
    settings = QSettings(str(tmp_path / "narrow.ini"), QSettings.Format.IniFormat)
    settings.setValue("tutorial/done", True)
    first = MainWindow(settings)
    first.resize(1400, 900)
    first.show()
    QCoreApplication.processEvents()
    assert first.properties_dock.width() >= main_window_module.SIDEBAR_MIN_WIDTH
    # Even a layout saved with the side panels squeezed opens them wide enough.
    first.properties_dock.dockAreaWidget().setFixedWidth(40)
    QCoreApplication.processEvents()
    first.properties_dock.dockAreaWidget().setMinimumWidth(0)
    first.properties_dock.dockAreaWidget().setMaximumWidth(16777215)
    first.close()
    second = MainWindow(settings)
    second.resize(1400, 900)
    second.show()
    QCoreApplication.processEvents()
    assert second.properties_dock.width() >= main_window_module.SIDEBAR_MIN_WIDTH
    assert second.results_dock.minimumWidth() == main_window_module.RESULTS_MIN_WIDTH
    second.close()


def test_the_plate_does_not_hide_the_part_from_below(window):
    plate = window.view.plotter.actors["plate"]
    assert plate.GetProperty().GetBackfaceCulling()
    normals = np.asarray(plate.GetMapper().GetInput().GetCellData().GetNormals() or [])
    if normals.size:  # culled from below only if it faces up
        assert np.all(normals[:, 2] > 0)


def test_alt_click_picks_only_the_flat_part(window, monkeypatch):
    calls = []
    surface = window.surface
    monkeypatch.setattr(
        surface, "grow_flat", lambda t, a: calls.append(("flat", a)) or np.array([t])
    )
    window.view.last_alt = True  # what a click with Alt held leaves
    window.pick_triangle(facing(window, [0, 0, 1]))
    assert calls == [("flat", main_window_module.FLAT_ANGLE_DEG)]
    assert window.view.last_alt is False  # used once
    window.pick_triangle(facing(window, [0, 0, 1]))
    assert len(calls) == 1  # a plain click grows the whole face
    window.pick_triangle(facing(window, [0, 0, 1]), flat=True)
    assert len(calls) == 2


def test_the_critical_point_has_a_label(app):
    import pyvista as pv

    from fea3d.ui.results_panel import ResultsPanel, clear_critical

    plotter = pv.Plotter(off_screen=True)
    panel = ResultsPanel(plotter)
    panel.summary = {
        "critical_points": [
            {"position_mm": [1.0, 2.0, 3.0], "safety_factor": 0.5, "region": "walls"},
        ]
    }
    panel.show_critical(0)
    assert "critical" in plotter.actors
    assert any(name.startswith("critical_label") for name in plotter.actors)
    clear_critical(plotter)
    assert not any(name.startswith("critical") for name in plotter.actors)
    plotter.close()
