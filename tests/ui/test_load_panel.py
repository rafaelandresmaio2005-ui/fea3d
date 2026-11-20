"""Supports, loads and running the analysis from the window (pedido 18). Marked gui."""

import re
import time
from pathlib import Path

import numpy as np
import pytest

pytestmark = pytest.mark.gui

QtWidgets = pytest.importorskip("PySide6.QtWidgets")

from PySide6.QtCore import QCoreApplication, QSettings  # noqa: E402

from fea3d.compute.executor import JobState  # noqa: E402
from fea3d.ui import load_panel as load_panel_module  # noqa: E402
from fea3d.ui.i18n import TRANSLATIONS, read_ts  # noqa: E402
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


def add(window, kind: str, direction, **values):
    window.pick_triangle(facing(window, direction))
    panel = window.load_panel
    if "force" in values:
        for spin, v in zip(panel.force, values["force"], strict=True):
            spin.setValue(v)
    if "pressure" in values:
        panel.pressure.setValue(values["pressure"])
    return panel.add_item(kind)


def wait_for(panel, timeout=300):
    deadline = time.monotonic() + timeout
    while panel.job.state is JobState.RUNNING and time.monotonic() < deadline:
        QCoreApplication.processEvents()
        time.sleep(0.05)
    for _ in range(5):
        panel._poll()
        QCoreApplication.processEvents()


def test_selecting_faces(window):
    panel = window.load_panel
    assert not panel.fixed_button.isEnabled()
    window.pick_triangle(facing(window, [-1, 0, 0]))
    assert panel.selection.size == 2  # the two triangles of the 10 x 5 mm end
    assert panel.selection_area == pytest.approx(50)
    assert panel.fixed_button.isEnabled()
    window.pick_triangle(facing(window, [1, 0, 0]), add=True)
    assert panel.selection.size == 4
    window.pick_triangle(facing(window, [1, 0, 0]), add=True)  # again: removed
    assert panel.selection.size == 2
    window.clear_selection()
    assert panel.selection.size == 0


def test_items_become_the_load_case(window):
    window.apply_preferences(Preferences(language="en").with_unit("force", "kN"))
    fixed = add(window, "fixed", [-1, 0, 0])
    force = add(window, "force", [1, 0, 0], force=(0, 0, -0.05))  # kN
    pressure = add(window, "pressure", [0, 0, 1], pressure=0.2)
    case = window.load_panel.load_case()
    assert [s.type for s in case.supports] == ["fixed"]
    assert [load.type for load in case.loads] == ["force", "pressure"]
    assert case.loads[0].force == pytest.approx((0, 0, -50))  # stored in N
    assert case.loads[1].pressure == pytest.approx(0.2)
    assert case.supports[0].faces == tuple(int(t) for t in fixed.triangles)
    assert force.name == "Force 1"
    assert pressure.name == "Pressure 1"
    marks = window.view.mesh.cell_data["marks"]
    assert set(np.unique(marks[fixed.triangles])) == {2}  # supports
    assert set(np.unique(marks[force.triangles])) == {3}  # loads
    assert window.load_panel.run_button.isEnabled()
    window.load_panel.list.setCurrentRow(2)
    window.load_panel.remove_selected()
    assert len(window.load_panel.items) == 2


def test_cannot_run_without_a_support(window):
    add(window, "force", [1, 0, 0], force=(0, 0, -10))
    assert not window.load_panel.run_button.isEnabled()


def test_run_the_analysis_from_the_window(window):
    """Pedido 18: open a 3MF, define supports and loads on faces, calculate."""
    add(window, "fixed", [-1, 0, 0])
    add(window, "force", [1, 0, 0], force=(0, 0, -10))
    panel = window.load_panel
    finished = []
    panel.finished.connect(finished.append)
    assert panel.run()
    assert panel.cancel_button.isEnabled()
    wait_for(panel)
    assert panel.job.state is JobState.DONE, panel.status.text()
    assert len(finished) == 1
    folder = Path(finished[0])
    assert (folder / "results.yaml").exists()
    assert (folder / "fields.vtu").exists()
    assert panel.status.text().startswith("Done. Safety factor ")
    assert panel.progress.value() == 100


def test_cancel_from_the_window(window, tmp_path):
    add(window, "fixed", [-1, 0, 0])
    add(window, "force", [1, 0, 0], force=(0, 0, -10))
    panel = window.load_panel
    panel.element_size.setValue(0.3)
    panel.run()
    panel.cancel()
    assert panel.job.state is JobState.CANCELLED
    assert panel.status.text() == "Cancelled."
    assert not (tmp_path / "results").exists() or not any((tmp_path / "results").iterdir())


def test_every_text_of_the_panel_has_a_portuguese_translation():
    table = read_ts(TRANSLATIONS / "fea3d_pt.ts")
    source = Path(load_panel_module.__file__).read_text(encoding="utf-8")
    for text in re.findall(r'self\.tr\(\s*"([^"]+)"', source):
        assert ("LoadCasePanel", text) in table, text
