"""The guided tour moves on by itself as each step is done. Marked gui."""

import time
import types

import numpy as np
import pytest
import yaml

pytestmark = pytest.mark.gui

QtWidgets = pytest.importorskip("PySide6.QtWidgets")

from PySide6.QtCore import QCoreApplication, QSettings  # noqa: E402

from fea3d.compute.executor import JobState  # noqa: E402
from fea3d.ui.i18n import TRANSLATIONS, install_language, read_ts  # noqa: E402
from fea3d.ui.main_window import MainWindow  # noqa: E402
from fea3d.ui.preferences import Preferences  # noqa: E402
from fea3d.ui.tutorial import SETTINGS_KEY, Tutorial  # noqa: E402

from ..core.slicer.conftest import make_bambu_3mf  # noqa: E402, F401 (fixture)


@pytest.fixture(scope="module")
def app():
    return QtWidgets.QApplication.instance() or QtWidgets.QApplication([])


@pytest.fixture
def window(app, tmp_path, monkeypatch):
    monkeypatch.setenv("FEA3D_CACHE", str(tmp_path / "cache"))
    settings = QSettings(str(tmp_path / "fea3d.ini"), QSettings.Format.IniFormat)
    win = MainWindow(settings)
    win.apply_preferences(Preferences(language="en", decimal="point"))
    win.load_panel.results_root = tmp_path / "results"
    win.load_panel.rve_voxels_per_line = 1.5
    settings.setValue(SETTINGS_KEY, True)  # no automatic start: the tests start it
    win.show()
    yield win
    if win.load_panel.job is not None:
        win.load_panel.job.cancel()
    win.close()
    install_language("en")


def facing(window, direction) -> int:
    normals = window.surface.mesh.face_normals
    return int(np.flatnonzero(normals @ np.asarray(direction, float) > 0.99)[0])


def test_the_tour_follows_what_the_user_does(window, make_bambu_3mf, tmp_path):  # noqa: F811
    tour = window.tutorial
    tour.start()
    assert tour.active
    assert tour.step == "welcome"
    tour.check()
    assert tour.step == "welcome"  # waits for Next
    tour.next_button.click()
    assert tour.step == "open"

    window.open_project(make_bambu_3mf())
    tour.check()
    assert tour.step == "rotate"  # opening also chose the only part

    window.view.plotter.camera.azimuth += 30
    tour.check()
    assert tour.step == "select_support"

    window.pick_triangle(facing(window, [-1, 0, 0]))
    tour.check()
    assert tour.step == "support"
    assert (
        tour.frame.geometry().contains(
            window.load_panel.fixed_button.mapTo(
                window, window.load_panel.fixed_button.rect().center()
            )
        )
        or not window.load_panel.fixed_button.isVisible()
    )

    window.load_panel.fixed_button.click()
    tour.check()
    assert tour.step == "select_load"  # the support's faces do not count as a new pick

    window.pick_triangle(facing(window, [1, 0, 0]))
    tour.check()
    assert tour.step == "load"

    window.load_panel.force[2].setValue(-10)
    window.load_panel.force_button.click()
    tour.check()
    assert tour.step == "calculate"

    window.load_panel.run_button.click()
    tour.check()
    assert tour.step == "wait"
    deadline = time.monotonic() + 300
    while window.load_panel.job.state is JobState.RUNNING and time.monotonic() < deadline:
        QCoreApplication.processEvents()
        time.sleep(0.05)
    window.load_panel._poll()
    tour.check()
    assert tour.step == "explore"

    results = window.results_panel
    results.field.setCurrentIndex(results.field.findData("s33"))
    tour.check()
    assert tour.step == "compare"

    folder = tmp_path / "orientations"
    folder.mkdir()
    (folder / "comparison.yaml").write_text(
        yaml.safe_dump({"best": "as_printed", "orientations": []})
    )
    window.open_comparison(str(folder))
    tour.check()
    assert tour.step == "done"
    assert tour.next_button.text() == "Finish"
    tour.next_button.click()
    assert not tour.active
    assert window.settings.value(SETTINGS_KEY, type=bool)


def test_next_skips_and_close_ends(window):
    tour = window.tutorial
    tour.start()
    tour.next_button.click()
    tour.next_button.click()
    assert tour.step == "object"
    assert tour.counter.text() == "Step 3 of 13"
    tour.close_button.click()
    assert not tour.active
    assert not tour.frame.isVisible()


def test_starts_by_itself_only_the_first_time(app, tmp_path):
    settings = QSettings(str(tmp_path / "first.ini"), QSettings.Format.IniFormat)
    first = MainWindow(settings)
    first.show()
    deadline = time.monotonic() + 3
    while not first.tutorial.active and time.monotonic() < deadline:
        QCoreApplication.processEvents()
        time.sleep(0.05)
    assert first.tutorial.active
    first.tutorial.finish()
    first.close()
    second = MainWindow(settings)
    second.show()
    for _ in range(20):
        QCoreApplication.processEvents()
        time.sleep(0.05)
    assert not second.tutorial.active
    second.close()


def test_portuguese(window):
    window.apply_preferences(Preferences(language="pt"))
    window.tutorial.start()
    QCoreApplication.processEvents()
    assert window.tutorial.title.text() == "Bem-vindo ao FEA3D"
    assert window.tutorial.next_button.text() == "Seguinte"


def test_every_text_has_a_portuguese_translation():
    table = read_ts(TRANSLATIONS / "fea3d_pt.ts")
    for title, text in Tutorial.texts(types.SimpleNamespace(tr=lambda s: s)).values():
        assert ("Tutorial", title) in table, title
        assert ("Tutorial", text) in table, text[:40]
    for text in ("Step {0} of {1}", "Finish", "Next", "Close tutorial"):
        assert ("Tutorial", text) in table
