"""Licence, updates and feedback from the window (pedidos 40-42). Marked gui."""

import zipfile

import pytest

pytestmark = pytest.mark.gui

QtWidgets = pytest.importorskip("PySide6.QtWidgets")

from PySide6.QtCore import QSettings  # noqa: E402

from fea3d.ui.main_window import MainWindow  # noqa: E402
from fea3d.updates import Release  # noqa: E402


@pytest.fixture(scope="module")
def app():
    return QtWidgets.QApplication.instance() or QtWidgets.QApplication([])


@pytest.fixture
def window(app, tmp_path):
    win = MainWindow(QSettings(str(tmp_path / "s.ini"), QSettings.Format.IniFormat))
    yield win
    win.close()


def test_feedback_zip_from_the_window(window, tmp_path, monkeypatch):
    monkeypatch.setattr("pathlib.Path.home", lambda: tmp_path)
    monkeypatch.setattr(
        QtWidgets.QInputDialog, "getMultiLineText", staticmethod(lambda *a, **k: ("Slow.", True))
    )
    monkeypatch.setattr(QtWidgets.QMessageBox, "information", staticmethod(lambda *a, **k: None))
    window.message("something happened")
    path = window.send_feedback()
    with zipfile.ZipFile(path) as archive:
        assert archive.read("feedback.txt") == b"Slow."
        assert b"something happened" in archive.read("log.txt")


def test_an_update_is_a_notice(window):
    window._update_found(Release("1.0.1", "https://example.invalid/FEA3D.dmg"), quiet=True)
    assert window.view.notifications.cards["update"].notice.action == "Update"
    assert window.view.notifications.texts() == ["FEA3D 1.0.1 is out."]
    window._update_found(None, quiet=False)
    assert "up to date" in window.log.toPlainText()


def test_beta_licence_message(window, monkeypatch):
    shown = []
    monkeypatch.setattr(
        QtWidgets.QMessageBox, "information", staticmethod(lambda *a, **k: shown.append(a[2]))
    )
    window.show_license()
    assert shown == ["This is the beta: every feature is on, no licence needed."]
