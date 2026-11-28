"""The app's icons: line drawings on a 24 x 24 grid, coloured at run time.

Pedido 30: the icons come from Lucide (ISC licence, ``assets/lucide`` with its licence)
when its SVG is there, by the names in ``LUCIDE``; the others, and all of them when the
folder is empty, are FEA3D's own drawings in the same style (round caps, 2 px strokes).
The colour follows the theme. ``icon`` gives a QIcon (crisp on Retina screens, greyed
when disabled); ``icon_file`` writes the SVG to a cache folder for style sheets, which
can only take a file path.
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
    "anchor": '<path d="M12 3v10"/><path d="m8 9 4 4 4-4"/><path d="M4 16h16"/>'
    '<path d="m6 20 2-4M10 20l2-4M14 20l2-4M18 20l1.5-3"/>',
    "rollers": '<path d="M12 3v6"/><path d="M5 9h14"/><circle cx="8.5" cy="12.5" r="2.5"/>'
    '<circle cx="15.5" cy="12.5" r="2.5"/><path d="M4 18h16"/>',
    "arrow": '<path d="M12 3v14"/><path d="m6 11 6 6 6-6"/><path d="M5 21h14"/>',
    "pressure": '<path d="M7 3v9M12 3v9M17 3v9"/><path d="m5 10 2 2.5L9 10M10 10l2 2.5 2-2.5'
    'M15 10l2 2.5 2-2.5"/><path d="M4 17h16"/><path d="M4 21h16"/>',
    "undo": '<path d="M4 5v5h5"/><path d="M4.5 10A8 8 0 1 1 6 16"/>',
    "search": '<circle cx="11" cy="11" r="6.5"/><path d="m16 16 4.5 4.5"/>',
    "home": '<path d="M4 11 12 4l8 7"/><path d="M6 9.5V20h12V9.5"/><path d="M10 20v-5h4v5"/>',
    "info": '<circle cx="12" cy="12" r="9"/><path d="M12 11v6"/><path d="M12 7.5v.5"/>',
    "warning": '<path d="M12 3.5 21.5 20h-19z"/><path d="M12 10v4.5"/><path d="M12 17.5v.5"/>',
    "close": '<path d="m6 6 12 12M18 6 6 18"/>',
    "material": '<circle cx="12" cy="12" r="8"/><circle cx="12" cy="12" r="3"/><path d="M12 4v5"/>',
    "study": '<path d="M9 3h6"/><path d="M10 3v6l-5 9a2 2 0 0 0 2 3h10a2 2 0 0 0 2-3l-5-9V3"/>'
    '<path d="M7.5 15h9"/>',
    "mesh": '<path d="M4 4h16v16H4z"/><path d="M4 12h16M12 4v16M4 4l16 16"/>',
    "keyboard": '<rect x="3" y="6" width="18" height="12" rx="2"/>'
    '<path d="M7 10h.5M11 10h.5M15 10h.5M7 14h10"/>',
    "layers": '<path d="m12 4 9 4.5-9 4.5-9-4.5z"/><path d="m3 13 9 4.5 9-4.5"/>',
    "bolt": '<path d="M7 4h10l-1.5 3h-7z"/><path d="M10 7v13M14 7v13"/>'
    '<path d="M10 10l4 1.5M10 13l4 1.5M10 16l4 1.5"/>',
    "recent": '<circle cx="12" cy="12" r="9"/><path d="M12 7v5l3 2"/>',
}


LUCIDE_DIR = Path(__file__).parent / "assets" / "lucide"
#: FEA3D icon -> Lucide icon (same meaning). Supports, rollers and pressure stay ours:
#: Lucide has no engineering symbols for them.
LUCIDE = {
    "open": "folder-open",
    "settings": "sliders-horizontal",
    "iso": "box",
    "fit": "maximize",
    "clear": "square-x",
    "play": "play",
    "chevron_down": "chevron-down",
    "chevron_up": "chevron-up",
    "check": "check",
    "arrow": "arrow-down-to-line",
    "undo": "rotate-ccw",
    "search": "search",
    "home": "house",
    "info": "info",
    "warning": "triangle-alert",
    "close": "x",
    "material": "cylinder",
    "study": "flask-conical",
    "mesh": "grid-3x3",
    "keyboard": "keyboard",
    "layers": "layers",
    "recent": "clock",
    "bolt": "bolt",
}


def lucide_body(name: str) -> str | None:
    """The drawing inside the <svg> of the Lucide icon for ``name``, if it is there."""
    path = LUCIDE_DIR / f"{LUCIDE.get(name, '')}.svg"
    if name not in LUCIDE or not path.is_file():
        return None
    text = path.read_text(encoding="utf-8")
    start = text.find(">", text.find("<svg")) + 1
    end = text.rfind("</svg>")
    return text[start:end].strip() if 0 < start < end else None


def svg(name: str, colour: str, stroke: float = 2.0) -> str:
    body = lucide_body(name) or SHAPES[name]
    return (
        '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 24 24" fill="none" '
        f'stroke="{colour}" stroke-width="{stroke}" stroke-linecap="round" '
        f'stroke-linejoin="round">{body}</svg>'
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
