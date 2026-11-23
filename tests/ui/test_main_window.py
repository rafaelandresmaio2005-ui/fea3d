"""Main window: panels, languages, preferences and units (pedido 17). Marked gui."""

import re
from pathlib import Path

import pytest

pytestmark = pytest.mark.gui

QtWidgets = pytest.importorskip("PySide6.QtWidgets")

from PySide6.QtCore import QCoreApplication, QLocale, QSettings  # noqa: E402

from fea3d.ui import main_window as main_window_module  # noqa: E402
from fea3d.ui.i18n import TRANSLATIONS, install_language, read_ts  # noqa: E402
from fea3d.ui.main_window import MainWindow, PreferencesDialog  # noqa: E402
from fea3d.ui.preferences import (  # noqa: E402
    Preferences,
    load_preferences,
    save_preferences,
)

from ..core.slicer.conftest import make_bambu_3mf  # noqa: E402, F401 (fixture)

UI = Path(main_window_module.__file__).parent


@pytest.fixture(scope="module")
def app():
    return QtWidgets.QApplication.instance() or QtWidgets.QApplication([])


@pytest.fixture
def settings(tmp_path):
    return QSettings(str(tmp_path / "fea3d.ini"), QSettings.Format.IniFormat)


@pytest.fixture
def window(app, settings):
    win = MainWindow(settings)
    yield win
    win.close()
    install_language("en")


def test_panels(window):
    titles = {d.objectName(): d.windowTitle() for d in window.docks.dockWidgetsMap().values()}
    assert set(titles) == {"view", "project", "properties", "results", "log"}
    assert window.windowTitle() == "FEA3D"
    assert window.view_dock.isCentralWidget()


def test_english_then_portuguese(window, settings):
    window.apply_preferences(Preferences(language="en"))
    assert window.file_menu.title() == "&File"
    window.apply_preferences(Preferences(language="pt"))
    QCoreApplication.processEvents()
    assert window.file_menu.title() == "&Ficheiro"
    assert window.project_dock.windowTitle() == "Projeto"
    assert window.open_action.text() == "Abrir 3MF…"
    assert load_preferences(settings).language == "pt"


def test_every_text_of_the_window_has_a_portuguese_translation():
    table = read_ts(TRANSLATIONS / "fea3d_pt.ts")
    source = (UI / "main_window.py").read_text(encoding="utf-8")
    for context in ("MainWindow", "PreferencesDialog"):
        body = source.split(f"class {context}(", 1)[1].split("\nclass ", 1)[0]
        for text in re.findall(r'self\.tr\(\s*"([^"]+)"', body):
            assert (context, text) in table, (context, text)


def test_preferences_are_kept(settings):
    preferences = Preferences(language="pt", theme="light", decimal="comma").with_unit(
        "stress", "psi"
    )
    save_preferences(preferences, settings)
    assert load_preferences(settings) == preferences
    settings.setValue("theme", "purple")  # unknown values fall back to the defaults
    assert load_preferences(settings).theme == "dark"


def test_units_and_decimal_separator():
    preferences = Preferences(decimal="comma").with_unit("stress", "psi").with_unit("length", "in")
    assert preferences.format(12.5, "stress", 4) == "1813 psi"
    assert preferences.format(25.4, "length") == "1 in"
    assert Preferences(decimal="comma").format(12.5, "stress") == "12,5 MPa"
    assert Preferences(decimal="point").format(12.5, "stress") == "12.5 MPa"
    assert preferences.from_display(1, "length") == pytest.approx(25.4)
    temperature = Preferences().with_unit("temperature", "°F")
    assert temperature.to_display(100, "temperature") == pytest.approx(212)
    with pytest.raises(ValueError, match="not a unit of force"):
        Preferences().with_unit("force", "MPa")


def test_system_language_and_decimal(monkeypatch):
    assert Preferences(language="en").language_code() == "en"
    previous = QLocale()
    QLocale.setDefault(QLocale(QLocale.Language.Portuguese, QLocale.Country.Portugal))
    try:
        assert Preferences().decimal_point() == ","
    finally:
        QLocale.setDefault(previous)


def test_preferences_dialog_round_trip(window):
    original = Preferences(language="en", theme="light", decimal="point").with_unit("force", "kN")
    dialog = PreferencesDialog(original, window)
    assert dialog.preferences() == original


def test_theme_is_applied(window, app):
    window.apply_preferences(Preferences(theme="light"))
    assert app.property("fea3d_theme") == "light"
    window.apply_preferences(Preferences(theme="dark"))
    assert app.palette().window().color().name() == "#2d2d31"


def test_layout_is_kept(app, settings):
    first = MainWindow(settings)
    first.log_dock.toggleView(False)
    first.close()
    second = MainWindow(settings)
    assert second.log_dock.isClosed()
    second.close()


def test_open_a_project(window, make_bambu_3mf):  # noqa: F811
    assert window.open_project(make_bambu_3mf())
    assert window.project_tree.topLevelItem(0).childCount() == 1
    assert window.current_object().name == "bracket.stl"
    assert window.view.mesh is not None
    assert "Opened bracket.3mf" in window.log.toPlainText()


def test_texts_without_a_translation_keep_their_source(app):
    """Qt's own texts (the macOS application menu, dialog buttons) must not go blank."""
    install_language("pt")
    try:
        assert QCoreApplication.translate("QPlatformTheme", "OK") == "OK"
        assert QCoreApplication.translate("QMenuBar", "Hide %1") == "Hide %1"
        assert QCoreApplication.translate("MainWindow", "Quit") == "Sair"
    finally:
        install_language("en")
