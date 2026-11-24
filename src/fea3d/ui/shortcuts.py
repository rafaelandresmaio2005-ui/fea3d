"""The keyboard: the list of shortcuts (Shift+?) and the speed dial (Space).

:class:`ShortcutsDialog` lists the window's actions that have a shortcut, by menu, plus
the mouse. :class:`SpeedDial` is a small search box over the window: type part of the
name of a command or of a parameter and press Enter to run it or jump to it.
"""

from collections.abc import Callable
from dataclasses import dataclass

from PySide6.QtCore import QEvent, Qt
from PySide6.QtGui import QAction, QKeySequence
from PySide6.QtWidgets import (
    QDialog,
    QDialogButtonBox,
    QFrame,
    QHeaderView,
    QLineEdit,
    QListWidget,
    QListWidgetItem,
    QTreeWidget,
    QTreeWidgetItem,
    QVBoxLayout,
)

from fea3d.ui.icons import icon


def shortcut_text(action: QAction) -> str:
    keys = [k.toString(QKeySequence.SequenceFormat.NativeText) for k in action.shortcuts()]
    return "  ".join(k for k in keys if k)


def plain(text: str) -> str:
    """A menu text without its & marker and the trailing dots."""
    return text.replace("&", "").rstrip("…").strip()


class ShortcutsDialog(QDialog):
    def __init__(self, groups: list[tuple[str, list[QAction]]], parent=None):
        super().__init__(parent)
        self.setMinimumSize(460, 520)
        layout = QVBoxLayout(self)
        self.tree = QTreeWidget()
        self.tree.setColumnCount(2)
        self.tree.setRootIsDecorated(False)
        self.tree.header().setSectionResizeMode(0, QHeaderView.ResizeMode.Stretch)
        self.tree.header().setSectionResizeMode(1, QHeaderView.ResizeMode.ResizeToContents)
        layout.addWidget(self.tree)
        buttons = QDialogButtonBox(QDialogButtonBox.StandardButton.Close)
        buttons.rejected.connect(self.reject)
        layout.addWidget(buttons)
        self.groups = groups
        self.retranslate()

    def retranslate(self) -> None:
        self.setWindowTitle(self.tr("Keyboard shortcuts"))
        self.tree.setHeaderLabels([self.tr("Command"), self.tr("Keys")])
        self.tree.clear()
        mouse = [
            (self.tr("Turn the view"), self.tr("Drag")),
            (self.tr("Move the view"), self.tr("Right or middle drag")),
            (self.tr("Zoom"), self.tr("Scroll")),
            (self.tr("Pick a face"), self.tr("Click")),
            (self.tr("Add or remove a face"), self.tr("Shift+click")),
        ]
        groups = [
            (title, [(plain(a.text()), shortcut_text(a)) for a in actions])
            for title, actions in self.groups
        ]
        groups.append((self.tr("Mouse"), mouse))
        for title, rows in groups:
            rows = [r for r in rows if r[1]]
            if not rows:
                continue
            header = QTreeWidgetItem(self.tree, [plain(title), ""])
            font = header.font(0)
            font.setBold(True)
            header.setFont(0, font)
            header.setFirstColumnSpanned(True)
            for name, keys in rows:
                QTreeWidgetItem(self.tree, [name, keys])

    def changeEvent(self, event) -> None:
        if event.type() == QEvent.Type.LanguageChange:
            self.retranslate()
        super().changeEvent(event)


@dataclass
class Command:
    text: str
    run: Callable[[], None]
    keys: str = ""
    glyph: str = ""


class SpeedDial(QFrame):
    """A search box for commands and parameters, opened with Space."""

    def __init__(self, commands: Callable[[], list[Command]], parent):
        super().__init__(parent, Qt.WindowType.Popup | Qt.WindowType.FramelessWindowHint)
        self.setObjectName("speedDial")
        self.setAttribute(Qt.WidgetAttribute.WA_StyledBackground, True)
        self.commands = commands
        layout = QVBoxLayout(self)
        layout.setContentsMargins(8, 8, 8, 8)
        self.field = QLineEdit()
        self.field.setObjectName("search")
        self.field.addAction(
            icon("search", "#909090", size=14), QLineEdit.ActionPosition.LeadingPosition
        )
        self.field.textChanged.connect(self._filter)
        self.field.returnPressed.connect(self.run_current)
        self.field.installEventFilter(self)
        self.list = QListWidget()
        self.list.itemActivated.connect(lambda _: self.run_current())
        self.list.itemClicked.connect(lambda _: self.run_current())
        layout.addWidget(self.field)
        layout.addWidget(self.list)
        self.setFixedSize(440, 360)
        self._shown: list[Command] = []
        self.retranslate()

    def retranslate(self) -> None:
        self.field.setPlaceholderText(self.tr("Type a command or a parameter"))

    def changeEvent(self, event) -> None:
        if event.type() == QEvent.Type.LanguageChange:
            self.retranslate()
        super().changeEvent(event)

    def open(self) -> None:
        window = self.parentWidget().window()
        corner = window.mapToGlobal(window.rect().topLeft())
        self.move(corner.x() + (window.width() - self.width()) // 2, corner.y() + 90)
        self.field.clear()
        self._filter("")
        self.show()
        self.raise_()
        self.activateWindow()
        self.field.setFocus()

    def _filter(self, text: str) -> None:
        words = text.casefold().split()
        self._shown = [c for c in self.commands() if all(w in c.text.casefold() for w in words)]
        self.list.clear()
        colour = self.palette().placeholderText().color().name()
        for command in self._shown:
            label = command.text if not command.keys else f"{command.text}    {command.keys}"
            item = QListWidgetItem(label)
            if command.glyph:
                item.setIcon(icon(command.glyph, colour, size=16))
            self.list.addItem(item)
        if self._shown:
            self.list.setCurrentRow(0)

    def run_current(self) -> None:
        row = self.list.currentRow()
        if 0 <= row < len(self._shown):
            command = self._shown[row]
            self.hide()
            command.run()

    def eventFilter(self, watched, event) -> bool:
        if watched is self.field and event.type() == QEvent.Type.KeyPress:
            if event.key() in (Qt.Key.Key_Down, Qt.Key.Key_Up):
                step = 1 if event.key() == Qt.Key.Key_Down else -1
                row = min(max(0, self.list.currentRow() + step), self.list.count() - 1)
                self.list.setCurrentRow(row)
                return True
            if event.key() == Qt.Key.Key_Escape:
                self.hide()
                return True
        return False
