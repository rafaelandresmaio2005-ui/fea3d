"""Make FEA3D.icns (and the PNG sizes) from src/fea3d/ui/assets/icon.svg.

python packaging/macos/make_icon.py   (macOS: needs iconutil, part of the system)
"""

import shutil
import subprocess
import sys
from pathlib import Path

from PySide6.QtCore import QByteArray, QRectF, Qt
from PySide6.QtGui import QGuiApplication, QImage, QPainter
from PySide6.QtSvg import QSvgRenderer

HERE = Path(__file__).parent
SVG = HERE.parents[1] / "src" / "fea3d" / "ui" / "assets" / "icon.svg"
SIZES = (16, 32, 64, 128, 256, 512, 1024)


def render(size: int, path: Path) -> None:
    image = QImage(size, size, QImage.Format.Format_ARGB32)
    image.fill(Qt.GlobalColor.transparent)
    painter = QPainter(image)
    painter.setRenderHint(QPainter.RenderHint.Antialiasing)
    QSvgRenderer(QByteArray(SVG.read_bytes())).render(painter, QRectF(0, 0, size, size))
    painter.end()
    image.save(str(path))


def main() -> int:
    QGuiApplication.instance() or QGuiApplication(sys.argv[:1])
    iconset = HERE / "FEA3D.iconset"
    shutil.rmtree(iconset, ignore_errors=True)
    iconset.mkdir()
    for size in SIZES[:-1]:
        render(size, iconset / f"icon_{size}x{size}.png")
        render(2 * size, iconset / f"icon_{size}x{size}@2x.png")
    png = HERE.parents[1] / "packaging" / "windows" / "icon-256.png"
    render(256, png)
    from PIL import Image  # the Windows icon (.ico), for the installer and the .exe

    sizes = [(n, n) for n in (16, 24, 32, 48, 64, 128, 256)]
    Image.open(png).save(png.with_name("FEA3D.ico"), sizes=sizes)
    subprocess.run(
        ["iconutil", "-c", "icns", str(iconset), "-o", str(HERE / "FEA3D.icns")], check=True
    )
    shutil.rmtree(iconset)
    print(HERE / "FEA3D.icns")
    return 0


if __name__ == "__main__":
    sys.exit(main())
