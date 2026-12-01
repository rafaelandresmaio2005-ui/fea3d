"""The app's dark (default) and light themes, in the style of the slicers (Orca Slicer,
Bambu Studio): white or charcoal panels, an indigo accent (chosen by Rafael, 28 Nov
2026), orange for what is selected, a dark bar of tabs on top and a rounded indigo button
to calculate.

Only the look is borrowed (colours, sizes, layout); the style sheet below is our own.
Fusion style, a palette and a style sheet, including the dock panels of QtAds.

Pedido 30, the design system: colours are the tokens below (``LIGHT``/``DARK``), sizes
come from one type scale (``TYPE``, px) and radii (``RADIUS``). The typeface is Inter
(SIL OFL), from ``assets/fonts`` when it is there, else as installed, else the system's.
"""

from pathlib import Path

from PySide6.QtCore import QByteArray
from PySide6.QtGui import QColor, QFont, QFontDatabase, QPalette
from PySide6.QtWidgets import QApplication

from fea3d.ui.icons import icon_file

FONTS_DIR = Path(__file__).parent / "assets" / "fonts"
FONT_FAMILY = "Inter"
#: Type scale (px): captions and hints, body text, section titles, dialog titles,
#: the brand in the top bar, the Home title.
TYPE = {"caption": 11, "body": 13, "section": 13, "title": 14, "brand": 15, "display": 26}
#: Corner radii (px): fields, cards and panels, pills (the primary button, search).
RADIUS = {"field": 3, "card": 6, "pill": 12}

LIGHT = {
    "window": "#ffffff",
    "base": "#ffffff",
    "alternate": "#f1f1f1",
    "text": "#262e30",
    "label": "#363636",
    "muted": "#6b6a6a",
    "disabled": "#acacac",
    "disabled_bg": "#f0f0f1",
    "button": "#dfdfdf",
    "button_hover": "#d4d4d4",
    "button_down": "#cecece",
    "accent": "#4f46e5",
    "accent_hover": "#6366f1",
    "accent_down": "#4338ca",
    "secondary": "#ff6f00",
    "error": "#d01b1b",
    "ok": "#1a8439",
    "separator": "#eeeeee",
    "border": "#dbdbdb",
    "item_checked": "#e0e7ff",
    "focus_bg": "#eef2ff",
    "title_top": "#f8f8f8",
    "title_bottom": "#f1f1f1",
    "topbar": "#3b4446",
    "topbar_text": "#ffffff",
    "topbar_muted": "#b4bcbd",
    "progress": "#dfdfdf",
}
DARK = {
    "window": "#2d2d31",
    "base": "#2d2d31",
    "alternate": "#36363b",
    "text": "#efeff0",
    "label": "#b2b3b5",
    "muted": "#909090",
    "disabled": "#65656a",
    "disabled_bg": "#333337",
    "button": "#3e3e45",
    "button_hover": "#4d4d54",
    "button_down": "#54545b",
    "accent": "#4f46e5",
    "accent_hover": "#6366f1",
    "accent_down": "#4338ca",
    "secondary": "#d15b00",
    "error": "#bb2a3a",
    "ok": "#73dc67",
    "separator": "#4c4c55",
    "border": "#4a4a51",
    "item_checked": "#2e2b5f",
    "focus_bg": "#26254a",
    "title_top": "#36363c",
    "title_bottom": "#36363b",
    "topbar": "#232326",
    "topbar_text": "#ffffff",
    "topbar_muted": "#a0a0a6",
    "progress": "#3e3e45",
}
#: Background of the 3D view (bottom, top).
VIEW_BACKGROUND = {"dark": ("#232327", "#3a3a40"), "light": ("#dfe2e2", "#f7f8f8")}
#: The print plate under the part (RGB 0-1) and its grid lines.
PLATE = {"dark": (0.204, 0.204, 0.226), "light": (0.260, 0.270, 0.270)}
PLATE_GRID = (0.9, 0.9, 0.9)


def colours(theme: str) -> dict[str, str]:
    return DARK if theme == "dark" else LIGHT


def scroll_bars(c: dict[str, str]) -> str:
    """Thin rounded scroll bars, as in the slicers (also needed inside the docks)."""
    return f"""
    QScrollBar:vertical {{ background: transparent; width: 10px; margin: 0; }}
    QScrollBar:horizontal {{ background: transparent; height: 10px; margin: 0; }}
    QScrollBar::handle {{ background: {c["button"]}; border-radius: 4px; margin: 2px; }}
    QScrollBar::handle:hover {{ background: {c["button_down"]}; }}
    QScrollBar::handle:vertical {{ min-height: 24px; }}
    QScrollBar::handle:horizontal {{ min-width: 24px; }}
    QScrollBar::add-line, QScrollBar::sub-line {{
        background: transparent; border: none; width: 0; height: 0;
    }}
    QScrollBar::add-page, QScrollBar::sub-page {{ background: transparent; }}

    """


def style_sheet(c: dict[str, str]) -> str:
    arrow_down = icon_file("chevron_down", c["muted"])
    arrow_up = icon_file("chevron_up", c["muted"])
    check = icon_file("check", "#ffffff")
    return (
        scroll_bars(c)
        + f"""
    QMainWindow, QDialog {{ background: {c["window"]}; }}
    QToolTip {{
        background: {c["window"]}; color: {c["text"]}; border: 1px solid {c["border"]};
        padding: 4px 6px;
    }}
    QLabel {{ color: {c["label"]}; }}
    QLabel:disabled {{ color: {c["disabled"]}; }}

    /* Top bar: dark, with the Prepare / Results tabs and the Calculate button */
    QToolBar#topbar {{
        background: {c["topbar"]}; border: none; padding: 5px 10px; spacing: 4px;
    }}
    QToolBar#topbar QLabel#brand {{
        color: {c["topbar_text"]}; font-weight: 700; font-size: {TYPE["brand"]}px;
        padding: 0 14px 0 4px;
    }}
    QToolBar#topbar QToolButton {{
        color: {c["topbar_muted"]}; background: transparent; border: none;
        border-radius: 4px; padding: 5px 7px;
    }}
    QToolBar#topbar QToolButton:hover {{ background: rgba(255, 255, 255, 0.10); }}
    QToolBar#topbar QToolButton[tab="true"] {{
        padding: 5px 18px; font-weight: 600; border-radius: 0;
        border-bottom: 2px solid transparent;
    }}
    QToolBar#topbar QToolButton[tab="true"]:checked {{
        color: {c["topbar_text"]}; border-bottom: 2px solid {LIGHT["accent"]};
    }}
    QToolBar#topbar QToolButton[tab="true"]:disabled {{ color: rgba(255, 255, 255, 0.28); }}
    QToolBar#topbar QToolButton[tab="true"]:hover:!checked {{ color: {c["topbar_text"]}; }}
    QToolBar#topbar QLabel#topStatus {{ color: {c["topbar_muted"]}; padding: 0 8px; }}
    QToolBar#topbar QProgressBar#topProgress {{ background: rgba(255, 255, 255, 0.14); }}

    /* Buttons */
    QPushButton {{
        background: {c["button"]}; color: {c["text"]}; border: none; border-radius: 4px;
        padding: 5px 14px; min-height: 18px;
    }}
    QPushButton:hover {{ background: {c["button_hover"]}; }}
    QPushButton:pressed, QPushButton:checked {{ background: {c["button_down"]}; }}
    QPushButton:disabled {{ background: {c["disabled_bg"]}; color: {c["disabled"]}; }}
    QPushButton#primary {{
        background: {c["accent"]}; color: #ffffff; border-radius: {RADIUS["pill"]}px;
        padding: 0 18px; min-height: 26px; font-weight: 600;
    }}
    QPushButton#primary:hover {{ background: {c["accent_hover"]}; }}
    QPushButton#primary:pressed {{ background: {c["accent_down"]}; }}
    QPushButton#primary:disabled {{
        background: rgba(255, 255, 255, 0.12); color: rgba(255, 255, 255, 0.40);
    }}
    QWidget#tutorial QPushButton#primary:disabled {{
        background: {c["disabled_bg"]}; color: {c["disabled"]};
    }}

    /* Inputs */
    QLineEdit, QAbstractSpinBox, QComboBox {{
        background: {c["base"]}; color: {c["text"]}; border: 1px solid {c["border"]};
        border-radius: 3px; padding: 3px 6px; min-height: 18px;
        selection-background-color: {c["accent"]};
    }}
    QLineEdit:hover, QAbstractSpinBox:hover, QComboBox:hover {{
        border-color: {c["accent"]};
    }}
    QLineEdit:focus, QAbstractSpinBox:focus, QComboBox:focus {{
        border-color: {c["accent"]}; background: {c["focus_bg"]};
    }}
    QLineEdit:disabled, QAbstractSpinBox:disabled, QComboBox:disabled {{
        background: {c["disabled_bg"]}; color: {c["disabled"]};
    }}
    QComboBox {{ padding-right: 22px; }}
    QComboBox::drop-down {{ border: none; width: 20px; }}
    QComboBox::down-arrow {{ image: url({arrow_down}); width: 12px; height: 12px; }}
    QComboBox QAbstractItemView {{
        background: {c["base"]}; color: {c["text"]}; border: 1px solid {c["border"]};
        selection-background-color: {c["item_checked"]}; selection-color: {c["text"]};
        outline: none;
    }}
    QAbstractSpinBox {{ padding-right: 18px; }}
    QAbstractSpinBox::up-button, QAbstractSpinBox::down-button {{
        border: none; width: 16px; background: transparent;
    }}
    QAbstractSpinBox::up-button {{ subcontrol-position: top right; }}
    QAbstractSpinBox::down-button {{ subcontrol-position: bottom right; }}
    QAbstractSpinBox::up-arrow {{ image: url({arrow_up}); width: 9px; height: 9px; }}
    QAbstractSpinBox::down-arrow {{ image: url({arrow_down}); width: 9px; height: 9px; }}
    QCheckBox, QRadioButton {{ color: {c["label"]}; spacing: 6px; }}
    QCheckBox::indicator, QGroupBox::indicator {{
        width: 14px; height: 14px; border: 1px solid {c["border"]}; border-radius: 3px;
        background: {c["base"]};
    }}
    QCheckBox::indicator:hover, QGroupBox::indicator:hover {{ border-color: {c["accent"]}; }}
    QCheckBox::indicator:checked, QGroupBox::indicator:checked {{
        background: {c["accent"]}; border-color: {c["accent"]}; image: url({check});
    }}

    /* Sections of the side panels */
    QGroupBox {{
        border: none; border-top: 1px solid {c["separator"]}; margin-top: 24px;
        padding-top: 8px; color: {c["text"]}; font-weight: 600;
    }}
    QGroupBox::title {{
        subcontrol-origin: margin; subcontrol-position: top left; left: 0;
        padding: 0 6px 0 0; color: {c["text"]};
    }}
    QGroupBox QLabel, QGroupBox QPushButton, QGroupBox QCheckBox {{ font-weight: normal; }}

    /* Lists, trees, logs */
    QListView, QTreeView, QTableView, QPlainTextEdit, QTextEdit {{
        background: {c["base"]}; color: {c["text"]}; border: 1px solid {c["separator"]};
        border-radius: 4px; outline: none;
    }}
    QListView::item, QTreeView::item {{ padding: 4px 2px; border-radius: 3px; }}
    QListView::item:hover, QTreeView::item:hover, QTableView::item:hover {{
        background: {c["alternate"]};
    }}
    QListView::item:selected, QTreeView::item:selected, QTableView::item:selected {{
        background: {c["item_checked"]}; color: {c["text"]};
    }}
    QHeaderView::section {{
        background: qlineargradient(x1:0, y1:0, x2:0, y2:1,
            stop:0 {c["title_top"]}, stop:1 {c["title_bottom"]});
        color: {c["text"]}; border: none; border-bottom: 1px solid {c["separator"]};
        padding: 4px 6px; font-weight: 600;
    }}
    QProgressBar {{
        background: {c["progress"]}; border: none; border-radius: 3px; max-height: 8px;
        color: transparent;
    }}
    QProgressBar::chunk {{ background: {c["accent"]}; border-radius: 3px; }}
    QSlider::groove:horizontal {{ height: 4px; background: {c["button"]}; border-radius: 2px; }}
    QSlider::sub-page:horizontal {{ background: {c["accent"]}; border-radius: 2px; }}
    QSlider::handle:horizontal {{
        width: 14px; margin: -6px 0; border-radius: 7px; background: {c["window"]};
        border: 2px solid {c["accent"]};
    }}
    /* Menus (outside macOS, where the menu bar is the system's) */
    QMenuBar {{ background: {c["window"]}; color: {c["text"]}; }}
    QMenuBar::item:selected {{ background: {c["alternate"]}; }}
    QMenu {{
        background: {c["base"]}; color: {c["text"]}; border: 1px solid {c["border"]};
        padding: 4px;
    }}
    QMenu::item {{ padding: 5px 24px 5px 12px; border-radius: 3px; }}
    QMenu::item:selected {{ background: {c["item_checked"]}; }}
    QMenu::item:disabled {{ color: {c["disabled"]}; }}
    QMenu::separator {{ height: 1px; background: {c["separator"]}; margin: 4px 8px; }}
    QStatusBar {{
        background: {c["window"]}; color: {c["muted"]}; border-top: 1px solid {c["separator"]};
    }}
    QStatusBar QLabel {{ color: {c["muted"]}; }}

    /* The support / load dialog over the 3D view, and the study panel */
    QFrame#conditionDialog {{
        background: {c["window"]}; border: 1px solid {c["border"]}; border-radius: 6px;
    }}
    QLabel#dialogTitle {{ color: {c["text"]}; font-weight: 600; font-size: {TYPE["title"]}px; }}
    QFrame#facesField {{
        background: {c["focus_bg"]}; border: 1.5px solid {c["accent"]}; border-radius: 4px;
    }}
    QFrame#facesField QLabel {{ color: {c["text"]}; }}
    QFrame#facesField QToolButton {{ border: none; color: {c["muted"]}; }}
    QPushButton#segment {{
        background: {c["base"]}; border: 1px solid {c["border"]}; padding: 4px 8px;
    }}
    QPushButton#segment:checked {{
        background: {c["item_checked"]}; border-color: {c["accent"]}; color: {c["text"]};
    }}
    QLabel#hint {{ color: {c["secondary"]}; }}
    QLabel#check {{ color: {c["secondary"]}; padding: 2px 0; }}
    QLabel#check[ok="true"] {{ color: {c["ok"]}; }}
    QToolBar#topbar QToolButton::menu-indicator {{ image: none; width: 0; }}

    /* Toolbar of the 3D view */
    QFrame#viewbar {{
        background: {c["window"]}; border: none; border-bottom: 1px solid {c["separator"]};
    }}
    QFrame#viewbar QToolButton {{
        background: transparent; border: none; border-radius: 4px; padding: 4px;
    }}
    QFrame#viewbar QToolButton:hover {{ background: {c["alternate"]}; }}
    QFrame#viewbar QToolButton:pressed {{ background: {c["item_checked"]}; }}
    QFrame#viewbar QFrame#viewbar_separator {{
        background: {c["separator"]}; border: none;
    }}
    QFrame#viewbar QLabel {{ color: {c["muted"]}; }}

    /* Side panel in boxes (Material, Study, Mesh and solver), as the slicers' sidebar */
    QFrame#settingsBox {{
        background: {c["base"]}; border: 1px solid {c["separator"]}; border-radius: 6px;
    }}
    /* No frames inside frames: lists in a box or a panel sit flat on it */
    QFrame#settingsBox QTreeView, QFrame#settingsBox QListView {{
        border: none; background: transparent;
    }}
    QTreeWidget#projectTree, QPlainTextEdit#log {{
        border: none; border-radius: 0; background: {c["window"]};
    }}
    QFrame#boxHeader {{
        background: qlineargradient(x1:0, y1:0, x2:0, y2:1,
            stop:0 {c["title_top"]}, stop:1 {c["title_bottom"]});
        border: none; border-bottom: 1px solid {c["separator"]};
        border-top-left-radius: 6px; border-top-right-radius: 6px;
    }}
    QLabel#boxTitle {{ color: {c["text"]}; font-weight: 600; }}
    QLabel#muted {{ color: {c["muted"]}; }}
    QLabel#parameter {{ color: {c["label"]}; }}
    QLabel#parameter[modified="true"] {{ color: {c["secondary"]}; }}
    QToolButton#reset {{ border: none; padding: 0; }}
    ParameterRow[found="true"] {{ background: {c["focus_bg"]}; border-radius: 3px; }}
    QCheckBox#switch {{ color: {c["muted"]}; spacing: 6px; }}
    QCheckBox#switch::indicator {{
        width: 26px; height: 14px; border-radius: 7px; border: none;
        background: {c["button"]}; image: none;
    }}
    QCheckBox#switch::indicator:checked {{ background: {c["accent"]}; image: none; }}
    QLineEdit#search {{ border-radius: 12px; padding: 3px 8px; }}

    /* Notices in the corner of the 3D view */
    QFrame#notice {{
        background: {c["window"]}; border: 1px solid {c["border"]};
        border-left: 3px solid {LIGHT["accent"]}; border-radius: 4px;
    }}
    QFrame#notice[level="warning"] {{ border-left-color: {LIGHT["secondary"]}; }}
    QFrame#notice[level="error"] {{ border-left-color: {LIGHT["error"]}; }}
    QLabel#noticeText {{ color: {c["text"]}; }}

    /* Results: legend (top left) and height slider (right), over the 3D view */
    QFrame#legend, QFrame#heightSlider {{
        background: {c["window"]}; border: 1px solid {c["border"]}; border-radius: 6px;
    }}
    QLabel#legendSummary {{ color: {c["label"]}; }}
    QLabel#heroCaption {{
        color: {c["muted"]}; font-size: {TYPE["caption"] + 1}px; font-weight: 600;
    }}
    QLabel#heroValue {{
        color: {c["text"]}; font-size: {TYPE["display"] + 6}px; font-weight: 700;
    }}
    QSlider::groove:vertical {{ width: 4px; background: {c["button"]}; border-radius: 2px; }}
    QSlider::add-page:vertical {{ background: {c["accent"]}; border-radius: 2px; }}
    QSlider::handle:vertical {{
        height: 14px; margin: 0 -6px; border-radius: 7px; background: {c["window"]};
        border: 2px solid {c["accent"]};
    }}

    /* Home tab */
    QWidget#home {{ background: {c["window"]}; }}
    QLabel#homeTitle {{ color: {c["text"]}; font-size: {TYPE["display"]}px; font-weight: 700; }}
    QFrame#homeLine {{ background: {c["separator"]}; border: none; }}
    QListWidget#recent::item {{ padding: 8px 6px; }}
    QPushButton#link {{
        background: transparent; color: {c["accent_hover"]}; padding: 0 4px; border: none;
    }}
    QPushButton#link:hover {{ text-decoration: underline; }}

    /* Speed dial (Space) */
    /* Tabs (Preferences) */
    QTabWidget::pane {{
        border: 1px solid {c["separator"]}; border-radius: {RADIUS["card"]}px; top: -1px;
    }}
    QTabBar::tab {{
        background: transparent; color: {c["muted"]}; padding: 6px 14px;
        border: none; border-bottom: 2px solid transparent; font-weight: 600;
    }}
    QTabBar::tab:selected {{ color: {c["text"]}; border-bottom-color: {c["accent"]}; }}
    QTabBar::tab:hover:!selected {{ color: {c["text"]}; }}

    /* Captions and hints */
    QLabel#muted, QLabel#hint, QLabel#check {{ font-size: {TYPE["caption"] + 1}px; }}
    QToolTip {{ border-radius: {RADIUS["field"]}px; }}

    QFrame#speedDial {{
        background: {c["window"]}; border: 1px solid {c["border"]}; border-radius: 8px;
    }}

    """
    )


def dock_style_sheet(c: dict[str, str]) -> str:
    """For the dock manager itself: QtAds gives it a style sheet of its own, which wins
    over the application's, so these rules go after it."""
    return (
        scroll_bars(c)
        + f"""
    /* Dock panels (QtAds): title bars like the slicers' side panel sections */
    ads--CDockContainerWidget, ads--CDockAreaWidget {{ background: {c["window"]}; }}
    ads--CDockAreaTitleBar {{
        background: qlineargradient(x1:0, y1:0, x2:0, y2:1,
            stop:0 {c["title_top"]}, stop:1 {c["title_bottom"]});
        border: none; border-bottom: 1px solid {c["separator"]}; min-height: 28px;
    }}
    ads--CDockWidgetTab {{
        background: transparent; border-style: solid; border-width: 0 0 3px 0;
        border-color: transparent; padding: 0 8px;
    }}
    ads--CDockWidgetTab QLabel {{ color: {c["muted"]}; font-weight: 600; }}
    ads--CDockWidgetTab[activeTab="true"] {{
        background: transparent; border-color: {c["accent"]};
    }}
    ads--CDockWidgetTab[activeTab="true"] QLabel {{ color: {c["text"]}; }}
    ads--CDockAreaTitleBar QToolButton {{ background: transparent; border: none; }}
    ads--CDockSplitter::handle {{ background: {c["separator"]}; }}
    ads--CDockSplitter::handle:vertical {{ height: 1px; }}
    ads--CDockSplitter::handle:horizontal {{ width: 1px; }}
    """
    )


_loaded: str | None = None


def load_fonts() -> str | None:
    """Add the bundled fonts once; the family to use (Inter) if it is there at all."""
    global _loaded
    if _loaded is None:
        found = []
        for path in sorted(FONTS_DIR.glob("*")):
            if path.suffix.lower() in (".ttf", ".otf", ".ttc"):
                # From the bytes: on macOS loading by path fails for files with extended
                # attributes (downloaded, iCloud), while the data loads fine.
                index = QFontDatabase.addApplicationFontFromData(QByteArray(path.read_bytes()))
                found += QFontDatabase.applicationFontFamilies(index) if index >= 0 else []
        families = found + QFontDatabase.families()
        # The variable font is "Inter Variable"; installed static fonts are "Inter".
        _loaded = next((f for f in families if f in (FONT_FAMILY, f"{FONT_FAMILY} Variable")), "")
    return _loaded or None


def apply_theme(app: QApplication, theme: str) -> None:
    c = colours(theme)
    app.setStyle("Fusion")
    # Light, mid, dark and shadow derived from these two (QtAds and Fusion draw with them).
    palette = QPalette(QColor(c["button"]), QColor(c["window"]))
    roles = {
        QPalette.ColorRole.Window: c["window"],
        QPalette.ColorRole.WindowText: c["text"],
        QPalette.ColorRole.Base: c["base"],
        QPalette.ColorRole.AlternateBase: c["alternate"],
        QPalette.ColorRole.Text: c["text"],
        QPalette.ColorRole.Button: c["button"],
        QPalette.ColorRole.ButtonText: c["text"],
        QPalette.ColorRole.Highlight: c["accent"],
        QPalette.ColorRole.HighlightedText: "#ffffff",
        QPalette.ColorRole.Link: c["accent"],
        QPalette.ColorRole.ToolTipBase: c["window"],
        QPalette.ColorRole.ToolTipText: c["text"],
        QPalette.ColorRole.PlaceholderText: c["muted"],
    }
    for role, value in roles.items():
        palette.setColor(role, QColor(value))
    for role in (
        QPalette.ColorRole.Text,
        QPalette.ColorRole.WindowText,
        QPalette.ColorRole.ButtonText,
    ):
        palette.setColor(QPalette.ColorGroup.Disabled, role, QColor(c["disabled"]))
    app.setPalette(palette)
    family = load_fonts()
    if family:
        font = QFont(family)
        font.setPointSizeF(app.font().pointSizeF())
        app.setFont(font)
    app.setStyleSheet(style_sheet(c))
    app.setProperty("fea3d_theme", theme)
