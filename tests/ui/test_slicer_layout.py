"""The layout taken from the slicers: Home tab, menus and shortcuts, side panel in boxes,
notices, and the results' legend and height slider. Marked gui."""

import re
from pathlib import Path

import numpy as np
import pytest

pytestmark = pytest.mark.gui

QtWidgets = pytest.importorskip("PySide6.QtWidgets")

from PySide6.QtCore import QCoreApplication, QEvent, QSettings, Qt  # noqa: E402
from PySide6.QtGui import QKeyEvent  # noqa: E402

from fea3d.ui import home, notifications, overlays, shortcuts, sidebar  # noqa: E402
from fea3d.ui.i18n import TRANSLATIONS, read_ts  # noqa: E402
from fea3d.ui.main_window import MainWindow, PreferencesDialog  # noqa: E402
from fea3d.ui.preferences import Preferences, load_preferences  # noqa: E402

from ..core.slicer.conftest import make_bambu_3mf  # noqa: E402, F401 (fixture)


@pytest.fixture(scope="module")
def app():
    return QtWidgets.QApplication.instance() or QtWidgets.QApplication([])


@pytest.fixture
def settings(tmp_path):
    return QSettings(str(tmp_path / "fea3d.ini"), QSettings.Format.IniFormat)


@pytest.fixture
def window(app, settings):
    win = MainWindow(settings)
    win.apply_preferences(Preferences(language="en", decimal="point"))
    yield win
    win.close()


def facing(window, direction) -> int:
    normals = window.surface.mesh.face_normals
    return int(np.flatnonzero(normals @ np.asarray(direction, float) > 0.99)[0])


# ----- Home -----


def test_starts_on_home_and_remembers_projects(window, settings, make_bambu_3mf):  # noqa: F811
    assert window.showing_home
    assert window.pages.currentWidget() is window.home
    assert window.home_tab.isChecked()
    assert not window.prepare_tab.isChecked()
    assert not window.home.recent.isVisible() or window.home.recent.count() == 0
    path = make_bambu_3mf()
    assert window.open_project(path)
    assert not window.showing_home
    assert window.pages.currentWidget() is window.docks
    assert window.prepare_tab.isChecked()
    assert home.recent_projects(settings) == [str(Path(path).resolve())]
    assert window.home.recent.count() == 1
    assert window.recent_menu.actions()[0].text() == Path(path).name
    window.show_home()
    assert window.home_tab.isChecked()
    assert not window.supports_button.isEnabled()
    window.home.clear_recent()
    assert home.recent_projects(settings) == []
    assert not window.clear_recent_action.isEnabled()


def test_recent_list_drops_missing_files_and_keeps_ten(settings, tmp_path):
    files = []
    for k in range(12):
        f = tmp_path / f"p{k}.3mf"
        f.write_bytes(b"x")
        files.append(f)
        home.remember_project(settings, f)
    paths = home.recent_projects(settings)
    assert len(paths) == home.RECENT_COUNT
    assert paths[0] == str(files[-1].resolve())
    files[-1].unlink()
    assert str(files[-1].resolve()) not in home.recent_projects(settings)


# ----- menus and shortcuts -----


def test_view_keys_and_tab(window, make_bambu_3mf):  # noqa: F811
    window.open_project(make_bambu_3mf())
    keys = {name: a.shortcut().toString() for name, a in window.view_actions.items()}
    assert keys == {
        "iso": "0", "top": "1", "bottom": "2", "front": "3", "rear": "4", "left": "5",
        "right": "6",
    }  # fmt: skip
    window.view_actions["top"].trigger()
    assert np.allclose(np.abs(window.view.plotter.camera.direction), [0, 0, 1])
    window.view_actions["left"].trigger()
    assert np.allclose(window.view.plotter.camera.direction, [1, 0, 0])
    assert window.switch_action.shortcut().toString() == "Tab"
    window.switch_action.trigger()  # no results yet: stays on Prepare
    assert not window.showing_results
    window.show_home()
    window.switch_action.trigger()
    assert not window.showing_home


def test_one_key_shortcuts_type_in_text_fields(window, app, monkeypatch):
    monkeypatch.setattr(QtWidgets.QApplication, "focusWidget", staticmethod(lambda: None))
    spin = window.load_panel.element_size
    for key, text in ((Qt.Key.Key_1, "1"), (Qt.Key.Key_Space, " ")):
        event = QKeyEvent(QEvent.Type.ShortcutOverride, key, Qt.KeyboardModifier.NoModifier, text)
        window.shortcut_guard.eventFilter(spin, event)
        assert event.isAccepted()
    # Tab moves the focus outside the 3D view, but switches the tabs inside it.
    tab = QKeyEvent(QEvent.Type.ShortcutOverride, Qt.Key.Key_Tab, Qt.KeyboardModifier.NoModifier)
    tab.ignore()
    window.shortcut_guard.eventFilter(window.load_panel.tree, tab)
    assert tab.isAccepted()
    tab = QKeyEvent(QEvent.Type.ShortcutOverride, Qt.Key.Key_Tab, Qt.KeyboardModifier.NoModifier)
    tab.ignore()
    window.shortcut_guard.eventFilter(window.view.plotter.interactor, tab)
    assert not tab.isAccepted()


def test_shortcuts_dialog_lists_the_keys(window, monkeypatch):
    shown = []
    monkeypatch.setattr(shortcuts.ShortcutsDialog, "exec", lambda self: shown.append(self))
    window.show_shortcuts()
    tree = shown[0].tree
    rows = {tree.topLevelItem(i).text(0): tree.topLevelItem(i).text(1)
            for i in range(tree.topLevelItemCount())}  # fmt: skip
    assert rows["Top view"] == "1"
    assert rows["Speed dial"] == "Space"
    assert rows["Zoom"] == "Scroll"


def test_speed_dial_runs_commands_and_finds_parameters(window, make_bambu_3mf):  # noqa: F811
    window.open_project(make_bambu_3mf())
    texts = [c.text for c in window.commands()]
    assert "Top view" in texts
    assert "Element order" in texts
    dial = window.speed_dial
    dial.open()
    dial.field.setText("element order")
    assert dial.list.count() == 1
    dial.run_current()
    box = window.load_panel.mesh_box
    assert box.showing_advanced
    assert window.load_panel.order_row.isVisibleTo(box)
    dial.open()
    dial.field.setText("top view")
    dial.run_current()
    assert np.allclose(np.abs(window.view.plotter.camera.direction), [0, 0, 1])


# ----- side panel in boxes -----


def test_changed_values_are_marked_and_reset(app):
    spin = QtWidgets.QDoubleSpinBox()
    spin.setValue(2.0)
    row = sidebar.ParameterRow("size", spin, 2.0)
    assert not row.modified
    assert row.reset_button.isHidden()
    spin.setValue(0.5)
    assert row.modified
    assert not row.reset_button.isHidden()
    assert row.label.property("modified") is True
    row.reset_button.click()
    assert spin.value() == 2.0
    assert row.reset_button.isHidden()


def test_advanced_rows_show_with_the_switch_or_when_changed(window):
    panel = window.load_panel
    box = panel.mesh_box
    assert not panel.order_row.isVisibleTo(box)
    assert panel.size_row.isVisibleTo(box)
    box.advanced.setChecked(True)
    assert panel.order_row.isVisibleTo(box)
    panel.order.setCurrentIndex(panel.order.findData(1))
    box.advanced.setChecked(False)
    assert panel.order_row.isVisibleTo(box)  # changed: stays in sight
    panel.critical_count.setValue(8)
    panel.project, panel.object_id = Path("x.3mf"), 1
    request = panel.request()
    assert request.order == 1
    assert request.critical_points == 8


def test_search_jumps_to_a_parameter(window):
    panel = window.load_panel
    row = panel.search.jump("critical")
    assert row is panel.critical_row
    assert panel.mesh_box.showing_advanced
    assert panel.search.jump("nothing like this") is None


def test_material_box_shows_the_constants(window):
    text = window.load_panel.material_info.text()
    assert "3200 MPa" in text
    assert "Not calibrated" in text


# ----- notices -----


def test_notices_say_what_is_missing_with_a_link(window, make_bambu_3mf):  # noqa: F811
    window.open_project(make_bambu_3mf())
    area = window.view.notifications
    assert area.texts() == [
        "Add a support: Supports in the top bar.",
        "Add a load: Loads in the top bar.",
    ]
    card = area.cards["issue:support"]
    card.label.linkActivated.emit("act")
    assert window.condition_dialog.active
    assert window.condition_dialog.kind == "fixed"
    window.condition_dialog.cancel()
    window.pick_triangle(facing(window, [-1, 0, 0]))
    window.load_panel.add_item("fixed")
    assert area.texts() == ["Add a load: Loads in the top bar."]
    area.dismiss("issue:load")
    assert area.texts() == []
    window.pick_triangle(facing(window, [1, 0, 0]))
    window.load_panel.add_item("force", value=(0, 0, 0))
    assert area.texts() == ["Force 1 is zero."]


def test_failed_analysis_is_a_notice(window):
    window.load_panel.failed.emit("no memory")
    assert window.view.notifications.texts() == ["The calculation failed: no memory"]
    assert window.view.notifications.cards["failed"].notice.level == "error"


# ----- results overlays -----


def test_legend_and_height_slider_drive_the_results(window, monkeypatch):
    import pyvista as pv

    panel = window.results_panel
    grid = pv.ImageData(dimensions=(3, 3, 5), spacing=(1, 1, 1)).cast_to_unstructured_grid()
    for key in ("safety_factor", "von_mises", "s33", "t13", "t23", "s11", "s22", "t12"):
        grid.cell_data[key] = np.linspace(1, 3, grid.n_cells)
    grid.point_data["displacement_magnitude"] = np.zeros(grid.n_points)
    grid.cell_data["cell_id"] = np.arange(grid.n_cells)
    panel.grid = grid
    panel.summary = {"max_displacement_mm": 0.1, "max_von_mises_mpa": 3.0}
    window.show_results()
    legend, slider = window.view.legend, window.view.height_slider
    assert not legend.isHidden()
    assert not slider.isHidden()
    assert legend.field.count() == panel.field.count()
    legend.field.setCurrentIndex(2)
    assert panel.field.currentIndex() == 2
    panel.field.setCurrentIndex(1)
    assert legend.field.currentIndex() == 1
    slider.slider.setValue(50)
    assert panel.cut_box.isChecked()
    assert panel.cut_axis.currentText() == "Z"
    assert panel.cut_position.value() == 50
    assert slider.cut_height() == pytest.approx(2.0)
    panel.cut_box.setChecked(False)
    assert slider.slider.value() == 100
    window.show_model()
    assert legend.isHidden()
    assert slider.isHidden()


# ----- preferences -----


def test_preferences_in_tabs_with_the_3d_view(window, settings):
    original = Preferences(language="en", navigator=False, orthographic=True)
    dialog = PreferencesDialog(original, window)
    assert [dialog.tabs.tabText(i) for i in range(dialog.tabs.count())] == [
        "General",
        "Units",
        "3D view",
    ]
    assert dialog.preferences() == original
    window.orthographic_action.trigger()
    assert window.preferences.orthographic
    assert window.view.plotter.camera.parallel_projection
    assert load_preferences(settings).orthographic


# ----- texts -----


@pytest.mark.parametrize("module", [home, notifications, overlays, shortcuts])
def test_every_new_text_has_a_portuguese_translation(module):
    table = read_ts(TRANSLATIONS / "fea3d_pt.ts")
    source = Path(module.__file__).read_text(encoding="utf-8")
    parts = re.split(r"\nclass (\w+)\(", source)
    for name, body in zip(parts[1::2], parts[2::2], strict=True):
        for text in re.findall(r'self\.tr\(\s*"([^"]+)"\s*\)', body):
            assert (name, text) in table, (name, text)


def test_portuguese_home(window):
    window.apply_preferences(Preferences(language="pt"))
    QCoreApplication.processEvents()
    try:
        assert window.home_tab.text() == "Início"
        assert window.home.recent_title.text() == "Projetos recentes"
        assert window.load_panel.mesh_box.advanced.text() == "Avançado"
    finally:
        window.apply_preferences(Preferences(language="en"))
