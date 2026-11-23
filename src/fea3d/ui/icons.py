"""The app's icons: small line drawings on a 24 x 24 grid, coloured at run time.

Drawn for FEA3D (round caps, 2 px strokes), so the colour follows the theme. ``icon``
gives a QIcon (crisp on Retina screens, greyed when disabled); ``icon_file`` writes the
SVG to a cache folder for style sheets, which can only take a file path.
"""

import tempfile
from pathlib import Path

from PySide6.QtCore import QByteArray, QRectF, Qt
from PySide6.QtGui import QGuiApplication, QIcon, QImage, QPainter, QPixmap
from PySide6.QtSvg import QSvgRenderer

SHAPES = {
    "open": '<path d="M3 7a2 2 0 0 1 2-2h4l2 2h8a2 2 0 0 1 2 2v8a2 2 0 0 1-2 2H5'
    'a2 2 0 0 1-2-2z"/><path d="M3 10h18"/>',
    "settings": '<path d="M4 6h9M17 6h3M4 12h3M11 12h9M4 18h11M19 18h1"/>'
    '<circle cx="15" cy="6" r="2"/><circle cx="9" cy="12" r="2"/>'
    '<circle cx="17" cy="18" r="2"/>',
    "iso": '<path d="M12 3 20 7.5v9L12 21 4 16.5v-9z"/><path d="M4 7.5 12 12l8-4.5M12 12v9"/>',
    "top": '<rect x="4" y="4" width="16" height="16" rx="2"/><circle cx="12" cy="12" r="2.5"/>',
    "front": '<rect x="4" y="6" width="16" height="12" rx="2"/><path d="M4 14h16"/>',
    "side": '<rect x="7" y="4" width="10" height="16" rx="2"/><path d="M13 4v16"/>',
    "fit": '<path d="M4 9V5a1 1 0 0 1 1-1h4M15 4h4a1 1 0 0 1 1 1v4M20 15v4a1 1 0 0 1-1 1h-4'
    'M9 20H5a1 1 0 0 1-1-1v-4"/><rect x="9" y="9" width="6" height="6" rx="1"/>',
    "clear": '<path d="M4 8V5a1 1 0 0 1 1-1h3M16 4h3a1 1 0 0 1 1 1v3M20 16v3a1 1 0 0 1-1 1h-3'
    'M8 20H5a1 1 0 0 1-1-1v-3"/><path d="m9.5 9.5 5 5M14.5 9.5l-5 5"/>',
    "play": '<path d="M7 4.5v15l12-7.5z"/>',
    "chevron_down": '<path d="m6 9 6 6 6-6"/>',
    "chevron_up": '<path d="m6 15 6-6 6 6"/>',
    "check": '<path d="m5 12.5 4.5 4.5L19 7.5"/>',
}


def svg(name: str, colour: str, stroke: float = 2.0) -> str:
    return (
        '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 24 24" fill="none" '
        f'stroke="{colour}" stroke-width="{stroke}" stroke-linecap="round" '
        f'stroke-linejoin="round">{SHAPES[name]}</svg>'
    )


def pixmap(name: str, colour: str, size: int = 18) -> QPixmap:
    app = QGuiApplication.instance()
    ratio = app.devicePixelRatio() if app is not None else 2.0
    ratio = max(ratio, 2.0)
    image = QImage(round(size * ratio), round(size * ratio), QImage.Format.Format_ARGB32)
    image.fill(Qt.GlobalColor.transparent)
    painter = QPainter(image)
    painter.setRenderHint(QPainter.RenderHint.Antialiasing)
    QSvgRenderer(QByteArray(svg(name, colour).encode())).render(
        painter, QRectF(0, 0, image.width(), image.height())
    )
    painter.end()
    result = QPixmap.fromImage(image)
    result.setDevicePixelRatio(ratio)
    return result


def icon(name: str, colour: str, disabled: str | None = None, size: int = 18) -> QIcon:
    result = QIcon()
    result.addPixmap(pixmap(name, colour, size), QIcon.Mode.Normal)
    result.addPixmap(pixmap(name, disabled or colour, size), QIcon.Mode.Disabled)
    return result


def icon_file(name: str, colour: str) -> str:
    """An SVG file of the icon, for ``image: url(...)`` in style sheets."""
    folder = Path(tempfile.gettempdir()) / "fea3d-icons"
    folder.mkdir(exist_ok=True)
    path = folder / f"{name}-{colour.lstrip('#')}.svg"
    if not path.exists():
        path.write_text(svg(name, colour, 2.4), encoding="utf-8")
    return path.as_posix()
