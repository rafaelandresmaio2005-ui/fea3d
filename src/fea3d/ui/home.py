"""The Home tab: open a project, reopen a recent one, or start the tutorial.

The recent projects are kept in the settings (``recent``), newest first, without the
files that no longer exist. The list shows the name of each 3MF and its folder.
"""

from pathlib import Path

from PySide6.QtCore import QEvent, QSettings, QSize, Qt, Signal
from PySide6.QtWidgets import (
    QFrame,
    QHBoxLayout,
    QLabel,
    QListWidget,
    QListWidgetItem,
    QPushButton,
    QVBoxLayout,
    QWidget,
)

from fea3d.ui.icons import icon

RECENT_KEY = "recent"
RECENT_COUNT = 10


def recent_projects(settings: QSettings) -> list[str]:
    stored = settings.value(RECENT_KEY, [])
    if isinstance(stored, str):  # QSettings gives a single string for a one-item list
        stored = [stored]
    return [p for p in (stored or []) if Path(p).is_file()]


def remember_project(settings: QSettings, path: str | Path) -> list[str]:
    path = str(Path(path).resolve())
    paths = [path] + [p for p in recent_projects(settings) if p != path]
    paths = paths[:RECENT_COUNT]
    settings.setValue(RECENT_KEY, paths)
    settings.sync()
    return paths


def forget_projects(settings: QSettings) -> None:
    settings.setValue(RECENT_KEY, [])
    settings.sync()


class HomePage(QWidget):
    #: A recent project to open.
    open_requested = Signal(str)
    #: The file dialog, to open another project.
    browse_requested = Signal()
    tutorial_requested = Signal()
    recent_cleared = Signal()

    def __init__(self, settings: QSettings, parent=None):
        super().__init__(parent)
        self.settings = settings
        self.setObjectName("home")
        self.setAttribute(Qt.WidgetAttribute.WA_StyledBackground, True)
        outer = QHBoxLayout(self)
        outer.setContentsMargins(48, 40, 48, 40)
        outer.addStretch(1)
        column = QVBoxLayout()
        column.setSpacing(14)
        outer.addLayout(column, 4)
        outer.addStretch(1)

        self.title = QLabel()
        self.title.setObjectName("homeTitle")
        self.subtitle = QLabel()
        self.subtitle.setObjectName("muted")
        self.subtitle.setWordWrap(True)
        column.addWidget(self.title)
        column.addWidget(self.subtitle)

        actions = QHBoxLayout()
        self.open_button = QPushButton()
        self.open_button.setObjectName("primary")
        self.open_button.setIcon(icon("open", "#ffffff", size=16))
        self.open_button.clicked.connect(self.browse_requested.emit)
        self.tutorial_button = QPushButton()
        self.tutorial_button.clicked.connect(self.tutorial_requested.emit)
        actions.addWidget(self.open_button)
        actions.addWidget(self.tutorial_button)
        actions.addStretch()
        column.addLayout(actions)

        line = QFrame()
        line.setObjectName("homeLine")
        line.setFixedHeight(1)
        column.addSpacing(8)
        column.addWidget(line)

        header = QHBoxLayout()
        self.recent_title = QLabel()
        self.recent_title.setObjectName("boxTitle")
        self.clear_button = QPushButton()
        self.clear_button.setObjectName("link")
        self.clear_button.setCursor(Qt.CursorShape.PointingHandCursor)
        self.clear_button.clicked.connect(self.clear_recent)
        header.addWidget(self.recent_title)
        header.addStretch()
        header.addWidget(self.clear_button)
        column.addLayout(header)

        self.recent = QListWidget()
        self.recent.setObjectName("recent")
        self.recent.setIconSize(QSize(22, 22))
        self.recent.itemActivated.connect(self._activated)
        self.recent.itemClicked.connect(self._activated)
        column.addWidget(self.recent)
        self.empty = QLabel()
        self.empty.setObjectName("muted")
        column.addWidget(self.empty)
        column.addStretch(1)
        self.retranslate()

    def retranslate(self) -> None:
        self.title.setText(self.tr("FEA3D"))
        self.subtitle.setText(
            self.tr(
                "Strength of FDM printed parts: open a 3MF project saved by Bambu Studio or "
                "Orca Slicer, put supports and loads on it and calculate."
            )
        )
        self.open_button.setText(self.tr("Open 3MF…"))
        self.tutorial_button.setText(self.tr("Tutorial"))
        self.recent_title.setText(self.tr("Recent projects"))
        self.clear_button.setText(self.tr("Clear"))
        self.empty.setText(self.tr("No recent projects yet."))
        self.refresh()

    def changeEvent(self, event) -> None:
        if event.type() == QEvent.Type.LanguageChange:
            self.retranslate()
        super().changeEvent(event)

    def refresh(self) -> None:
        self.recent.clear()
        colour = self.palette().placeholderText().color().name()
        for path in recent_projects(self.settings):
            item = QListWidgetItem(icon("recent", colour, size=22), "")
            item.setText(f"{Path(path).name}\n{Path(path).parent}")
            item.setData(Qt.ItemDataRole.UserRole, path)
            item.setToolTip(path)
            self.recent.addItem(item)
        has = self.recent.count() > 0
        rows = sum(self.recent.sizeHintForRow(i) for i in range(self.recent.count()))
        self.recent.setFixedHeight(rows + 2 * self.recent.frameWidth() + 8)
        self.recent.setVisible(has)
        self.clear_button.setVisible(has)
        self.empty.setVisible(not has)

    def clear_recent(self) -> None:
        forget_projects(self.settings)
        self.refresh()
        self.recent_cleared.emit()

    def _activated(self, item: QListWidgetItem) -> None:
        self.open_requested.emit(item.data(Qt.ItemDataRole.UserRole))
