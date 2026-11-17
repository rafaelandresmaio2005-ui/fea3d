"""Prototype 2 window, driven without a mouse. Needs Qt and OpenGL (marked gui)."""

import numpy as np
import pytest
import trimesh

pytestmark = pytest.mark.gui

QtWidgets = pytest.importorskip("PySide6.QtWidgets")

from PySide6.QtCore import QLocale, Qt  # noqa: E402

from fea3d.ui.face_picker import FacePickerWindow  # noqa: E402

ENGLISH = QLocale(QLocale.Language.English, QLocale.Country.UnitedStates)
PORTUGUESE = QLocale(QLocale.Language.Portuguese, QLocale.Country.Portugal)


@pytest.fixture(scope="module")
def app():
    return QtWidgets.QApplication.instance() or QtWidgets.QApplication([])


@pytest.fixture(autouse=True)
def english_numbers():
    """Labels follow the system's regional format; pin it so the tests do not depend on it."""
    previous = QLocale()
    QLocale.setDefault(ENGLISH)
    yield
    QLocale.setDefault(previous)


@pytest.fixture
def window(app, tmp_path):
    path = tmp_path / "box.stl"
    trimesh.creation.box(extents=(10, 20, 30)).export(path)
    win = FacePickerWindow()
    win.open_file(path)
    yield win
    win.plotter.close()
    win.close()


def _triangle_facing(window, direction) -> int:
    normals = window.surface.mesh.face_normals
    return int(np.flatnonzero(normals @ np.asarray(direction, float) > 0.999)[0])


def test_opens_the_file(window):
    assert window.labels["file"].text() == "box.stl"
    assert window.labels["mesh"].text() == "12 triangles"
    assert window.labels["area"].text() == "-"


def test_click_selects_a_face_and_shows_area_and_normal(window):
    window.pick_triangle(_triangle_facing(window, (0, 0, 1)))
    assert window.labels["area"].text() == "200.000 mm²"
    assert window.labels["normal"].text() == "(+0.0000, +0.0000, +1.0000)"
    assert window.labels["flat"].text() == "yes"
    assert window.display_mesh.cell_data["selected"].sum() == 2


def test_shift_click_adds_and_removes(window):
    top = _triangle_facing(window, (0, 0, 1))
    window.pick_triangle(top)
    window.pick_triangle(_triangle_facing(window, (1, 0, 0)), add=True)
    assert window.labels["area"].text() == "800.000 mm²"
    window.pick_triangle(top, add=True)  # toggles the top face off
    assert window.labels["area"].text() == "600.000 mm²"


def test_plain_click_replaces_and_clear_empties(window):
    window.pick_triangle(_triangle_facing(window, (0, 0, 1)))
    window.pick_triangle(_triangle_facing(window, (0, 1, 0)))
    assert window.labels["area"].text() == "300.000 mm²"
    window.clear_selection()
    assert window.labels["area"].text() == "-"
    assert window.display_mesh.cell_data["selected"].sum() == 0


def test_numbers_follow_the_regional_format(window):
    QLocale.setDefault(PORTUGUESE)
    window.pick_triangle(_triangle_facing(window, (0, 0, 1)))
    assert window.labels["area"].text() == "200,000 mm²"
    assert window.labels["normal"].text() == "(+0,0000; +0,0000; +1,0000)"
    assert window.labels["centroid"].text() == "(0,00; 0,00; 15,00) mm"


@pytest.mark.parametrize("locale", [ENGLISH, PORTUGUESE])
def test_panel_values_are_never_cut(app, window, locale):
    QLocale.setDefault(locale)
    window.show()
    triangle = int(np.argmax(window.surface.mesh.face_normals @ np.array([1.0, 2.0, 3.0])))
    window.pick_triangle(triangle)
    window.pick_triangle(_triangle_facing(window, (-1, 0, 0)), add=True)
    app.processEvents()
    for key, label in window.labels.items():
        box = label.contentsRect()
        flags = Qt.TextFlag.TextWordWrap if label.wordWrap() else Qt.AlignmentFlag.AlignLeft
        needed = label.fontMetrics().boundingRect(box, flags, label.text())
        assert needed.width() <= box.width(), f"{key}: {label.text()!r} is cut on the right"
        assert needed.height() <= box.height(), f"{key}: {label.text()!r} is cut at the bottom"


def test_long_file_names_are_shortened(window, tmp_path):
    path = tmp_path / ("a_very_long_part_name_exported_from_the_slicer_" * 2 + ".stl")
    trimesh.creation.box(extents=(1, 1, 1)).export(path)
    window.open_file(path)
    assert len(window.labels["file"].text()) <= 32
    assert "…" in window.labels["file"].text()
    assert window.labels["file"].toolTip() == path.name


def test_bad_file_shows_an_error_and_keeps_the_part(window, tmp_path, monkeypatch):
    errors = []
    monkeypatch.setattr(QtWidgets.QMessageBox, "critical", lambda *args: errors.append(args[2]))
    bad = tmp_path / "bad.stl"
    bad.write_text("not a mesh")
    window.open_file(bad)
    assert errors
    assert window.labels["file"].text() == "box.stl"
