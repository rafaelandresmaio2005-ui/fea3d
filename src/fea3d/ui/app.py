"""Start the app: ``fea3d [project.3mf]``."""

import os
import sys

from PySide6.QtCore import QCoreApplication
from PySide6.QtWidgets import QApplication


def main(argv: list[str] | None = None) -> int:
    argv = sys.argv if argv is None else argv
    QCoreApplication.setOrganizationName("FEA3D")
    QCoreApplication.setApplicationName("FEA3D")
    app = QApplication.instance() or QApplication(argv)
    from pathlib import Path

    from PySide6.QtGui import QIcon

    from fea3d.ui import icons  # its folder holds the assets, also inside the built app

    app.setWindowIcon(QIcon(str(Path(icons.__file__).parent / "assets" / "icon.svg")))
    from fea3d.ui.main_window import MainWindow

    window = MainWindow()
    if os.environ.get("FEA3D_SMOKE_TEST"):  # packaging check (pedido 39): it starts, it quits
        window.close()
        return 0
    window.show()
    if len(argv) > 1:
        window.open_project(argv[1])
    return app.exec()


if __name__ == "__main__":
    sys.exit(main())
