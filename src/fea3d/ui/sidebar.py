"""Pieces of the side panel, laid out in boxes as the slicers do it.

A :class:`SettingsBox` has a header (icon, title and, on the right, an optional
"Advanced" switch) and rows of parameters under it. A :class:`ParameterRow` is a label
and an editor; when the value differs from the default the label turns orange and a
round arrow appears that puts the default back. Rows marked advanced only show with the
box's switch on. :class:`ParameterSearch` finds a parameter by name and jumps to it.

These widgets have no texts of their own: the panel that builds them passes them in,
translated, so they stay in the panel's translation context.
"""

from collections.abc import Callable

from PySide6.QtCore import QStringListModel, Qt, QTimer, Signal
from PySide6.QtWidgets import (
    QAbstractSpinBox,
    QCheckBox,
    QComboBox,
    QCompleter,
    QFrame,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QToolButton,
    QVBoxLayout,
    QWidget,
)

from fea3d.ui.icons import icon

#: The slicers' orange, for values changed from the default.
MODIFIED = "#ff6f00"


class ParameterRow(QWidget):
    """A label, an editor and, when the value is not the default, a reset arrow."""

    changed = Signal()

    def __init__(self, key: str, editor: QWidget, default, advanced: bool = False, parent=None):
        super().__init__(parent)
        self.key = key
        self.editor = editor
        self.default = default
        self.advanced = advanced
        layout = QHBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(6)
        self.label = QLabel()
        self.label.setObjectName("parameter")
        self.label.setMinimumWidth(96)
        self.label.setBuddy(editor)
        self.reset_button = QToolButton()
        self.reset_button.setObjectName("reset")
        self.reset_button.setAutoRaise(True)
        self.reset_button.setIcon(icon("undo", MODIFIED, size=14))
        self.reset_button.clicked.connect(self.reset)
        layout.addWidget(self.label)
        layout.addWidget(editor, 1)
        layout.addWidget(self.reset_button)
        signal = {
            QComboBox: "currentIndexChanged",
            QCheckBox: "toggled",
        }
        for kind, name in signal.items():
            if isinstance(editor, kind):
                getattr(editor, name).connect(self._update)
                break
        else:
            if isinstance(editor, QAbstractSpinBox):
                editor.valueChanged.connect(self._update)
        self._update()

    def value(self):
        if isinstance(self.editor, QComboBox):
            return self.editor.currentData()
        if isinstance(self.editor, QCheckBox):
            return self.editor.isChecked()
        return self.editor.value()

    def set_value(self, value) -> None:
        if isinstance(self.editor, QComboBox):
            self.editor.setCurrentIndex(max(0, self.editor.findData(value)))
        elif isinstance(self.editor, QCheckBox):
            self.editor.setChecked(bool(value))
        else:
            self.editor.setValue(value)

    def set_text(self, text: str, tip: str = "") -> None:
        self.label.setText(text)
        self.label.setToolTip(tip)
        self.editor.setToolTip(tip)

    @property
    def modified(self) -> bool:
        value = self.value()
        if isinstance(value, float) and isinstance(self.default, float | int):
            return abs(value - self.default) > 1e-9 * max(1.0, abs(self.default))
        return value != self.default

    def reset(self) -> None:
        self.set_value(self.default)

    def _update(self, *_) -> None:
        modified = self.modified
        self.reset_button.setVisible(modified)
        self.label.setProperty("modified", modified)
        self.label.style().unpolish(self.label)
        self.label.style().polish(self.label)
        self.changed.emit()

    def flash(self) -> None:
        """Mark the row for a moment (after a search jumped to it)."""
        self.setProperty("found", True)
        self._repolish()
        QTimer.singleShot(1500, self._unflash)

    def _unflash(self) -> None:
        self.setProperty("found", False)
        self._repolish()

    def _repolish(self) -> None:
        self.style().unpolish(self)
        self.style().polish(self)
        self.setAttribute(Qt.WidgetAttribute.WA_StyledBackground, True)


class SettingsBox(QFrame):
    """A box of the side panel: a header and, under it, rows and other widgets."""

    def __init__(self, glyph: str, advanced_switch: bool = False, parent=None):
        super().__init__(parent)
        self.setObjectName("settingsBox")
        self.glyph = glyph
        outer = QVBoxLayout(self)
        outer.setContentsMargins(0, 0, 0, 0)
        outer.setSpacing(0)
        self.header = QFrame()
        self.header.setObjectName("boxHeader")
        header = QHBoxLayout(self.header)
        header.setContentsMargins(10, 6, 8, 6)
        header.setSpacing(8)
        self.icon = QLabel()
        self.title = QLabel()
        self.title.setObjectName("boxTitle")
        header.addWidget(self.icon)
        header.addWidget(self.title, 1)
        self.advanced: QCheckBox | None = None
        if advanced_switch:
            self.advanced = QCheckBox()
            self.advanced.setObjectName("switch")
            self.advanced.toggled.connect(self._show_rows)
            header.addWidget(self.advanced)
        outer.addWidget(self.header)
        self.body = QWidget()
        self.body.setObjectName("boxBody")
        self.layout_ = QVBoxLayout(self.body)
        self.layout_.setContentsMargins(10, 8, 10, 10)
        self.layout_.setSpacing(6)
        outer.addWidget(self.body)
        self.rows: list[ParameterRow] = []

    def set_title(self, text: str, colour: str) -> None:
        self.title.setText(text)
        self.icon.setPixmap(icon(self.glyph, colour, size=16).pixmap(16, 16))

    def add_row(self, row: ParameterRow) -> ParameterRow:
        self.rows.append(row)
        self.layout_.addWidget(row)
        self._show_rows()
        return row

    def add_widget(self, widget: QWidget, stretch: int = 0) -> QWidget:
        self.layout_.addWidget(widget, stretch)
        return widget

    @property
    def showing_advanced(self) -> bool:
        return self.advanced is not None and self.advanced.isChecked()

    def _show_rows(self, *_) -> None:
        for row in self.rows:
            # A changed advanced value stays in sight, as the slicers keep it.
            row.setVisible(not row.advanced or self.showing_advanced or row.modified)


class ParameterSearch(QLineEdit):
    """Find a parameter by its name, show it (turning Advanced on) and focus it."""

    def __init__(self, rows: Callable[[], list[tuple[SettingsBox, ParameterRow]]], parent=None):
        super().__init__(parent)
        self.setObjectName("search")
        self.setClearButtonEnabled(True)
        self.rows = rows
        self.model = QStringListModel(self)
        completer = QCompleter(self.model, self)
        completer.setCaseSensitivity(Qt.CaseSensitivity.CaseInsensitive)
        completer.setFilterMode(Qt.MatchFlag.MatchContains)
        completer.activated.connect(self.jump)
        self.setCompleter(completer)
        self.returnPressed.connect(lambda: self.jump(self.text()))
        self.addAction(icon("search", "#909090", size=14), QLineEdit.ActionPosition.LeadingPosition)

    def refresh(self) -> None:
        self.model.setStringList([row.label.text() for _, row in self.rows()])

    def find(self, text: str) -> tuple[SettingsBox, ParameterRow] | None:
        text = text.strip().casefold()
        if not text:
            return None
        matches = [(b, r) for b, r in self.rows() if text in r.label.text().casefold()]
        exact = [(b, r) for b, r in matches if r.label.text().casefold() == text]
        return (exact or matches or [None])[0]

    def jump(self, text: str) -> ParameterRow | None:
        found = self.find(text)
        if found is None:
            return None
        box, row = found
        if row.advanced and box.advanced is not None:
            box.advanced.setChecked(True)
        row.setVisible(True)
        row.editor.setFocus()
        row.flash()
        QTimer.singleShot(0, self.clear)
        return row
