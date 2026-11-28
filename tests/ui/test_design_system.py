"""The design system (pedido 30): tokens, typeface and icons. Marked gui."""

import pytest

pytestmark = pytest.mark.gui

QtWidgets = pytest.importorskip("PySide6.QtWidgets")

from fea3d.ui import icons, theme  # noqa: E402


@pytest.fixture(scope="module")
def app():
    return QtWidgets.QApplication.instance() or QtWidgets.QApplication([])


def test_every_lucide_icon_has_our_drawing_to_fall_back_on():
    assert set(icons.LUCIDE) <= set(icons.SHAPES)


def test_lucide_svg_is_used_when_it_is_there(tmp_path, monkeypatch):
    monkeypatch.setattr(icons, "LUCIDE_DIR", tmp_path)
    assert icons.lucide_body("search") is None
    assert '<circle cx="11" cy="11" r="6.5"/>' in icons.svg("search", "#000")
    (tmp_path / "search.svg").write_text(
        '<svg xmlns="http://www.w3.org/2000/svg" width="24" height="24" viewBox="0 0 24 24" '
        'stroke="currentColor"><path d="m21 21-4.3-4.3"/><circle cx="11" cy="11" r="8"/></svg>'
    )
    drawing = icons.svg("search", "#123456")
    assert '<circle cx="11" cy="11" r="8"/>' in drawing
    assert 'stroke="#123456"' in drawing
    assert icons.lucide_body("rollers") is None  # not a Lucide icon: always ours


def test_sizes_come_from_the_tokens(app):
    sheet = theme.style_sheet(theme.colours("light"))
    assert f"font-size: {theme.TYPE['display']}px" in sheet
    assert f"border-radius: {theme.RADIUS['pill']}px" in sheet
    assert "QTabBar::tab:selected" in sheet


def test_typeface(app):
    family = theme.load_fonts()
    assert family in ("Inter", "Inter Variable")  # bundled in ui/assets/fonts
    theme.apply_theme(app, "light")
    assert app.font().family() == family
