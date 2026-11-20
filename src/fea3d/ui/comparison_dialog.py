"""Six orientations side by side (pedido 20): safety factor, displacement, failure mode.

The best orientation (highest safety factor) is in bold. A double click on a row opens
that orientation's results in the Results panel.
"""

from pathlib import Path

from PySide6.QtCore import Qt, Signal
from PySide6.QtGui import QFont
from PySide6.QtWidgets import (
    QAbstractItemView,
    QDialog,
    QHeaderView,
    QLabel,
    QTableWidget,
    QTableWidgetItem,
    QVBoxLayout,
)

from fea3d.compute.compare import ComparisonRow
from fea3d.ui.preferences import Preferences


class ComparisonDialog(QDialog):
    #: The results folder of the row opened.
    row_opened = Signal(str)

    def __init__(self, rows: list[ComparisonRow], preferences: Preferences, parent=None):
        super().__init__(parent)
        self.rows = rows
        self.preferences = preferences
        self.setWindowTitle(self.tr("Orientations compared"))
        self.resize(820, 320)
        layout = QVBoxLayout(self)
        self.hint = QLabel(self.tr("Double-click a row to see its maps."))
        layout.addWidget(self.hint)
        self.table = QTableWidget(len(rows), 4)
        self.table.setHorizontalHeaderLabels(
            [
                self.tr("Orientation"),
                self.tr("Safety factor"),
                self.tr("Largest displacement"),
                self.tr("Critical point fails"),
            ]
        )
        self.table.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
        self.table.setSelectionBehavior(QAbstractItemView.SelectionBehavior.SelectRows)
        self.table.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeMode.Stretch)
        self.table.verticalHeader().setVisible(False)
        self.table.cellDoubleClicked.connect(self._open)
        layout.addWidget(self.table)
        self._fill()

    def orientation_names(self) -> dict[str, str]:
        return {
            "as_printed": self.tr("As printed"),
            "upside_down": self.tr("Upside down"),
            "front_down": self.tr("Front face down"),
            "back_down": self.tr("Back face down"),
            "left_down": self.tr("Left side down"),
            "right_down": self.tr("Right side down"),
        }

    def _number(self, value: float) -> str:
        return f"{value:.2f}".replace(".", self.preferences.decimal_point())

    def _fill(self) -> None:
        names = self.orientation_names()
        best = max(range(len(self.rows)), key=lambda i: self.rows[i].nominal, default=None)
        for i, row in enumerate(self.rows):
            if row.error:
                cells = [
                    names.get(row.orientation, row.orientation),
                    self.tr("failed"),
                    "",
                    row.error,
                ]
            else:
                low, nominal, high = row.safety_factor or (float("inf"),) * 3
                cells = [
                    names.get(row.orientation, row.orientation),
                    f"{self._number(nominal)} ({self._number(low)}–{self._number(high)})",
                    self.preferences.format(row.max_displacement, "length", 3),
                    row.mode or "",
                ]
            for j, text in enumerate(cells):
                item = QTableWidgetItem(text)
                item.setData(
                    Qt.ItemDataRole.UserRole, None if row.folder is None else str(row.folder)
                )
                if i == best:
                    font = QFont(item.font())
                    font.setBold(True)
                    item.setFont(font)
                self.table.setItem(i, j, item)

    def _open(self, row: int, _column: int = 0) -> None:
        folder = self.table.item(row, 0).data(Qt.ItemDataRole.UserRole)
        if folder and Path(folder, "results.yaml").exists():
            self.row_opened.emit(folder)
