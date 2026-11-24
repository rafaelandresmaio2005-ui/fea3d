"""Supports and loads made as in CAD simulation tools: menus, dialog, study tree, symbols.

Marked gui.
"""

import re
from pathlib import Path

import numpy as np
import pytest

pytestmark = pytest.mark.gui

QtWidgets = pytest.importorskip("PySide6.QtWidgets")

from PySide6.QtCore import QCoreApplication, QSettings  # noqa: E402

from fea3d.ui import conditions as conditions_module  # noqa: E402
from fea3d.ui.i18n import TRANSLATIONS, read_ts  # noqa: E402
from fea3d.ui.main_window import MainWindow  # noqa: E402
from fea3d.ui.preferences import Preferences  # noqa: E402

from ..core.slicer.conftest import make_bambu_3mf  # noqa: E402, F401 (fixture)


@pytest.fixture(scope="module")
def app():
    return QtWidgets.QApplication.instance() or QtWidgets.QApplication([])


@pytest.fixture
def window(app, tmp_path, make_bambu_3mf):  # noqa: F811
    settings = QSettings(str(tmp_path / "fea3d.ini"), QSettings.Format.IniFormat)
    win = MainWindow(settings)
    win.apply_preferences(Preferences(language="en", decimal="point"))
    assert win.open_project(make_bambu_3mf())
    yield win
    win.close()


def facing(window, direction) -> int:
    normals = window.surface.mesh.face_normals
    return int(np.flatnonzero(normals @ np.asarray(direction, float) > 0.99)[0])


def symbols(window) -> set[str]:
    return {n for n in window.view.plotter.actors if n.startswith(("symbol_", "preview_"))}


def test_menus_need_a_part(app, tmp_path):
    settings = QSettings(str(tmp_path / "empty.ini"), QSettings.Format.IniFormat)
    empty = MainWindow(settings)
    assert not empty.supports_button.isEnabled()
    assert not empty.loads_button.isEnabled()
    empty.close()


def test_force_normal_to_the_faces(window):
    dialog = window.condition_dialog
    window.pick_triangle(facing(window, [1, 0, 0]))  # picked before: Fusion-style too
    window.force_action.trigger()
    assert dialog.active
    assert dialog.normal_button.isChecked()
    assert not dialog.ok_button.isEnabled()  # no value yet
    dialog.magnitude.setValue(10)
    assert dialog.ok_button.isEnabled()
    assert "preview_symbol" in symbols(window)
    dialog.ok_button.click()
    assert not dialog.active
    (item,) = window.load_panel.items
    np.testing.assert_allclose(item.value, [-10, 0, 0], atol=1e-9)  # pushes into the end
    assert item.direction == "normal"
    assert f"symbol_{item.uid}" in symbols(window)
    assert "preview_symbol" not in symbols(window)
    assert window.load_panel.selection.size == 0  # OK clears the picked faces


def test_flip_pulls(window):
    window.pick_triangle(facing(window, [1, 0, 0]))
    window.force_action.trigger()
    dialog = window.condition_dialog
    dialog.magnitude.setValue(10)
    dialog.flip_button.setChecked(True)
    dialog.accept()
    np.testing.assert_allclose(window.load_panel.items[0].value, [10, 0, 0], atol=1e-9)


def test_faces_picked_with_the_dialog_open(window):
    window.fixed_action.trigger()
    dialog = window.condition_dialog
    assert not dialog.ok_button.isEnabled()
    assert dialog.faces_label.text() == "Click faces of the part"
    window.pick_triangle(facing(window, [-1, 0, 0]))
    assert dialog.faces_label.text() == "2 triangles picked"
    assert dialog.ok_button.isEnabled()
    for check in dialog.axis_checks:
        check.setChecked(False)
    assert not dialog.ok_button.isEnabled()
    dialog.axis_checks[0].setChecked(True)
    dialog.axis_checks[2].setChecked(True)
    dialog.accept()
    support = window.load_panel.load_case().supports[0]
    assert support.axes == (True, False, True)
    assert "Ux Uz" in window.load_panel.supports_node.child(0).text(0)


def test_cancel_changes_nothing(window):
    window.pick_triangle(facing(window, [-1, 0, 0]))
    window.pressure_action.trigger()
    window.condition_dialog.magnitude.setValue(1)
    window.condition_dialog.cancel()
    assert window.load_panel.items == []
    assert not symbols(window)


def test_edit_again_from_the_tree(window):
    window.pick_triangle(facing(window, [1, 0, 0]))
    window.force_action.trigger()
    dialog = window.condition_dialog
    dialog.vector_button.setChecked(True)
    dialog.vector[2].setValue(-10)
    dialog.accept()
    item = window.load_panel.items[0]
    window.load_panel.edit_requested.emit(item)  # what a double click does
    assert dialog.active
    assert dialog.title.text() == "Edit Force 1"
    assert dialog.vector_button.isChecked()
    assert dialog.vector[2].value() == pytest.approx(-10)
    np.testing.assert_array_equal(window.load_panel.selection, item.triangles)
    dialog.vector[2].setValue(-20)
    dialog.accept()
    assert len(window.load_panel.items) == 1
    np.testing.assert_allclose(item.value, [0, 0, -20])


def test_suppress_and_delete(window):
    panel = window.load_panel
    window.pick_triangle(facing(window, [-1, 0, 0]))
    fixed = panel.add_item("fixed")
    window.pick_triangle(facing(window, [1, 0, 0]))
    force = panel.add_item("force", value=(0, 0, -10))
    assert panel.run_button.isEnabled()
    assert panel.check_label.text() == "Ready to calculate."
    panel.set_suppressed(fixed, True)
    assert panel.load_case().supports == ()
    assert not panel.run_button.isEnabled()
    assert panel.check_label.text() == "Add a support: Supports in the top bar."
    assert "(suppressed)" in panel.supports_node.child(0).text(0)
    assert f"symbol_{fixed.uid}" not in symbols(window)
    marks = window.view.mesh.cell_data["marks"]
    assert set(np.unique(marks[fixed.triangles])) == {0}
    panel.set_suppressed(fixed, False)
    panel.remove_item(force)
    assert panel.loads_node.childCount() == 0
    assert panel.check_label.text() == "Add a load: Loads in the top bar."


def test_zero_loads_are_flagged(window):
    panel = window.load_panel
    window.pick_triangle(facing(window, [-1, 0, 0]))
    panel.add_item("fixed")
    window.pick_triangle(facing(window, [1, 0, 0]))
    panel.add_item("force", value=(0, 0, 0))
    assert panel.check_label.text() == "Force 1 is zero."
    assert not panel.run_button.isEnabled()


def test_portuguese(window):
    window.apply_preferences(Preferences(language="pt"))
    QCoreApplication.processEvents()
    try:
        assert window.supports_button.text() == "Apoios"
        assert window.force_action.text() == "Força"
        window.fixed_action.trigger()
        assert window.condition_dialog.ok_button.text() == "OK"
        assert window.condition_dialog.faces_caption.text() == "Faces"
        window.condition_dialog.cancel()
    finally:
        window.apply_preferences(Preferences(language="en"))


def test_every_text_of_the_dialog_has_a_portuguese_translation():
    table = read_ts(TRANSLATIONS / "fea3d_pt.ts")
    source = Path(conditions_module.__file__).read_text(encoding="utf-8")
    for text in re.findall(r'self\.tr\(\s*"([^"]+)"', source):
        assert ("ConditionDialog", text) in table, text
