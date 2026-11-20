"""Start the app: ``fea3d [project.3mf]``."""

import sys

from PySide6.QtCore import QCoreApplication
from PySide6.QtWidgets import QApplication


def main(argv: list[str] | None = None) -> int:
    argv = sys.argv if argv is None else argv
    QCoreApplication.setOrganizationName("FEA3D")
    QCoreApplication.setApplicationName("FEA3D")
    app = QApplication.instance() or QApplication(argv)
    from fea3d.ui.main_window import MainWindow

    window = MainWindow()
    window.show()
    if len(argv) > 1:
        window.open_project(argv[1])
    return app.exec()


if __name__ == "__main__":
    sys.exit(main())
