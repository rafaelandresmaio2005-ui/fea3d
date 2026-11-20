"""The app's own dark (default) and light themes: Fusion style, a palette and a little
style sheet, including the dock tabs of QtAds. Inter is used when it is installed."""

from PySide6.QtGui import QColor, QFont, QFontDatabase, QPalette
from PySide6.QtWidgets import QApplication

DARK = {
    "window": "#1e2125",
    "base": "#16181b",
    "alternate": "#23272c",
    "text": "#e6e8eb",
    "muted": "#9aa1aa",
    "button": "#2a2e34",
    "highlight": "#3b82f6",
    "border": "#34393f",
}
LIGHT = {
    "window": "#f3f4f6",
    "base": "#ffffff",
    "alternate": "#eef0f3",
    "text": "#16181b",
    "muted": "#5d6470",
    "button": "#e5e7eb",
    "highlight": "#2563eb",
    "border": "#cfd3d9",
}
#: Background of the 3D view (bottom, top).
VIEW_BACKGROUND = {"dark": ("#15171a", "#30343a"), "light": ("#d9dde3", "#f7f8fa")}


def colours(theme: str) -> dict[str, str]:
    return DARK if theme == "dark" else LIGHT


def apply_theme(app: QApplication, theme: str) -> None:
    c = colours(theme)
    app.setStyle("Fusion")
    palette = QPalette()
    roles = {
        QPalette.ColorRole.Window: c["window"],
        QPalette.ColorRole.WindowText: c["text"],
        QPalette.ColorRole.Base: c["base"],
        QPalette.ColorRole.AlternateBase: c["alternate"],
        QPalette.ColorRole.Text: c["text"],
        QPalette.ColorRole.Button: c["button"],
        QPalette.ColorRole.ButtonText: c["text"],
        QPalette.ColorRole.Highlight: c["highlight"],
        QPalette.ColorRole.HighlightedText: "#ffffff",
        QPalette.ColorRole.ToolTipBase: c["alternate"],
        QPalette.ColorRole.ToolTipText: c["text"],
        QPalette.ColorRole.PlaceholderText: c["muted"],
    }
    for role, value in roles.items():
        palette.setColor(role, QColor(value))
    palette.setColor(QPalette.ColorGroup.Disabled, QPalette.ColorRole.Text, QColor(c["muted"]))
    app.setPalette(palette)
    if "Inter" in QFontDatabase.families():
        font = QFont("Inter")
        font.setPointSizeF(app.font().pointSizeF())
        app.setFont(font)
    app.setStyleSheet(
        f"""
        QToolTip {{ border: 1px solid {c["border"]}; }}
        ads--CDockAreaTitleBar, ads--CDockWidgetTab {{ background: {c["window"]}; }}
        ads--CDockWidgetTab[activeTab="true"] {{
            background: {c["alternate"]}; border-bottom: 2px solid {c["highlight"]};
        }}
        ads--CDockWidgetTab QLabel {{ color: {c["text"]}; }}
        ads--CDockSplitter::handle {{ background: {c["border"]}; }}
        """
    )
    app.setProperty("fea3d_theme", theme)
