"""Recommend print settings (pedido 27) and export them as a 3MF (pedido 28).

:class:`GoalDialog` asks what the part must reach: the safety factor, and optionally a
largest deflection; and how many analyses to sample. :class:`RecommendationDialog`
shows the result: the recommended settings, least plastic first, with the predicted
and the confirmed values, and exports the chosen one as a 3MF for the slicer.
"""

from pathlib import Path

from PySide6.QtCore import QEvent, Qt, Signal
from PySide6.QtWidgets import (
    QCheckBox,
    QDialog,
    QDialogButtonBox,
    QDoubleSpinBox,
    QFileDialog,
    QFormLayout,
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QMessageBox,
    QPushButton,
    QSpinBox,
    QTableWidget,
    QTableWidgetItem,
    QVBoxLayout,
)

from fea3d.compute.recommend import DEFAULT_SPACE, Goal, read_recommendation, terms
from fea3d.ui.preferences import Preferences


class GoalDialog(QDialog):
    def __init__(self, preferences: Preferences, parent=None):
        super().__init__(parent)
        self.preferences = preferences
        form = QFormLayout(self)
        self.intro = QLabel()
        self.intro.setWordWrap(True)
        form.addRow(self.intro)
        self.safety = QDoubleSpinBox()
        self.safety.setRange(0.5, 20)
        self.safety.setSingleStep(0.5)
        self.safety.setValue(2.0)
        self.safety_label = QLabel()
        form.addRow(self.safety_label, self.safety)
        row = QHBoxLayout()
        self.limit = QCheckBox()
        self.deflection = QDoubleSpinBox()
        self.deflection.setRange(0.001, 1e4)
        self.deflection.setDecimals(3)
        self.deflection.setValue(1.0)
        self.deflection.setEnabled(False)
        self.limit.toggled.connect(self.deflection.setEnabled)
        row.addWidget(self.limit)
        row.addWidget(self.deflection, 1)
        self.deflection_label = QLabel()
        form.addRow(self.deflection_label, row)
        self.samples = QSpinBox()
        minimum = terms(len(DEFAULT_SPACE))
        self.samples.setRange(minimum, 80)
        self.samples.setValue(2 * minimum)
        self.samples_label = QLabel()
        form.addRow(self.samples_label, self.samples)
        buttons = QDialogButtonBox(
            QDialogButtonBox.StandardButton.Ok | QDialogButtonBox.StandardButton.Cancel
        )
        buttons.accepted.connect(self.accept)
        buttons.rejected.connect(self.reject)
        form.addRow(buttons)
        self.retranslate()

    def retranslate(self) -> None:
        self.setWindowTitle(self.tr("Recommend settings"))
        self.intro.setText(
            self.tr(
                "FEA3D varies the walls, the infill and the top and bottom layers, analyses "
                "each sample, and looks for the settings with the least plastic that reach "
                "the goal. Each analysis takes about as long as one calculation."
            )
        )
        self.safety_label.setText(self.tr("Safety factor at least"))
        self.deflection_label.setText(self.tr("Deflection at most"))
        self.deflection.setSuffix(" " + self.preferences.units["length"])
        self.samples_label.setText(self.tr("Analyses to sample"))

    def goal(self) -> Goal:
        limit = None
        if self.limit.isChecked():
            limit = self.preferences.from_display(self.deflection.value(), "length")
        return Goal(safety_factor=self.safety.value(), max_deflection=limit)


class RecommendationDialog(QDialog):
    #: The results folder of a confirmed recommendation, to show its maps.
    results_requested = Signal(str)

    def __init__(
        self,
        folder: str | Path,
        project: Path,
        object_id: int,
        preferences: Preferences,
        parent=None,
    ):
        super().__init__(parent)
        self.folder = Path(folder)
        self.project = Path(project)
        self.object_id = object_id
        self.preferences = preferences
        self.data = read_recommendation(self.folder)
        self.picks = self.data.get("recommended") or []
        self.setMinimumSize(720, 360)
        layout = QVBoxLayout(self)
        self.summary = QLabel()
        self.summary.setWordWrap(True)
        layout.addWidget(self.summary)
        self.table = QTableWidget()
        self.table.setSelectionBehavior(QTableWidget.SelectionBehavior.SelectRows)
        self.table.setSelectionMode(QTableWidget.SelectionMode.SingleSelection)
        self.table.setEditTriggers(QTableWidget.EditTrigger.NoEditTriggers)
        self.table.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeMode.Stretch)
        self.table.itemDoubleClicked.connect(lambda _: self.show_results())
        layout.addWidget(self.table, 1)
        self.note = QLabel()
        self.note.setWordWrap(True)
        self.note.setObjectName("muted")
        layout.addWidget(self.note)
        buttons = QHBoxLayout()
        self.results_button = QPushButton()
        self.results_button.clicked.connect(self.show_results)
        self.export_button = QPushButton()
        self.export_button.setObjectName("primary")
        self.export_button.clicked.connect(self.ask_export)
        self.close_button = QPushButton()
        self.close_button.clicked.connect(self.accept)
        buttons.addWidget(self.results_button)
        buttons.addStretch()
        buttons.addWidget(self.close_button)
        buttons.addWidget(self.export_button)
        layout.addLayout(buttons)
        self.retranslate()
        if self.picks:
            self.table.selectRow(0)
        self.export_button.setEnabled(bool(self.picks))
        self.results_button.setEnabled(bool(self.picks))

    def _number(self, value, digits: int = 2) -> str:
        if value is None:
            return "–"
        return f"{value:.{digits}f}".replace(".", self.preferences.decimal_point())

    def retranslate(self) -> None:
        self.setWindowTitle(self.tr("Recommended settings"))
        goal = self.data.get("goal", {})
        text = self.tr("Goal: safety factor at least {0}").format(
            self._number(goal.get("safety_factor"), 1)
        )
        if goal.get("max_deflection") is not None:
            text += self.tr(", deflection at most {0}").format(
                self.preferences.format(goal["max_deflection"], "length", 3)
            )
        samples = self.data.get("samples", [])
        good = sum(1 for s in samples if s.get("error") is None)
        text += "\n" + self.tr("{0} of {1} sampled analyses worked.").format(good, len(samples))
        if self.data.get("error"):
            text += "\n" + self.data["error"]
        elif not self.picks:
            text += "\n" + self.tr("No setting in the range reaches the goal.")
        self.summary.setText(text)
        headers = [
            self.tr("Walls"),
            self.tr("Infill"),
            self.tr("Top/bottom layers"),
            self.tr("SF predicted"),
            self.tr("SF confirmed"),
            self.tr("Deflection"),
            self.tr("Mass"),
            self.tr("Goal"),
        ]
        self.table.setColumnCount(len(headers))
        self.table.setHorizontalHeaderLabels(headers)
        self.table.setRowCount(len(self.picks))
        for row, pick in enumerate(self.picks):
            settings = pick["settings"]
            confirmed = pick.get("confirmed") or {}
            deflection = confirmed.get("max_displacement_mm")
            if deflection is None:
                deflection = pick["predicted"]["max_displacement_mm"]
            mass = confirmed.get("mass_g") or pick["predicted"]["mass_g"]
            cells = [
                settings.get("wall_loops", ""),
                settings.get("sparse_infill_density", ""),
                settings.get("top_shell_layers", ""),
                self._number(pick["predicted"]["safety_factor"]),
                self._number(confirmed.get("safety_factor")),
                self.preferences.format(deflection, "length", 3),
                f"{self._number(mass, 1)} g",
                "✓" if pick.get("meets_goal") else ("✗" if confirmed else "?"),
            ]
            for column, value in enumerate(cells):
                item = QTableWidgetItem(str(value))
                item.setTextAlignment(Qt.AlignmentFlag.AlignCenter)
                self.table.setItem(row, column, item)
        r2 = self.data.get("fit_quality", {}).get("safety_factor_r2")
        self.note.setText(
            self.tr(
                "Least plastic first. Predicted values come from the response surface "
                "(fit of the safety factor: R² {0}); confirmed ones from analysing the "
                "setting again. To check in N2, slice the exported 3MF and analyse its G-code."
            ).format(self._number(r2, 3))
        )
        self.results_button.setText(self.tr("Show the results"))
        self.export_button.setText(self.tr("Export 3MF…"))
        self.close_button.setText(self.tr("Close"))

    def changeEvent(self, event) -> None:
        if event.type() == QEvent.Type.LanguageChange:
            self.retranslate()
        super().changeEvent(event)

    def current(self) -> dict | None:
        row = self.table.currentRow()
        return self.picks[row] if 0 <= row < len(self.picks) else None

    def show_results(self) -> None:
        pick = self.current()
        if pick is not None and pick.get("folder"):
            self.results_requested.emit(str(self.folder / pick["folder"]))

    def export(self, destination: str | Path) -> Path:
        from fea3d.core.slicer.export3mf import export_3mf

        pick = self.current()
        return export_3mf(self.project, destination, self.object_id, pick["settings"])

    def ask_export(self) -> None:
        if self.current() is None:
            return
        suggestion = self.project.with_name(self.project.stem + " FEA3D.3mf")
        path, _ = QFileDialog.getSaveFileName(
            self, self.tr("Export 3MF"), str(suggestion), self.tr("3MF projects (*.3mf)")
        )
        if not path:
            return
        try:
            out = self.export(path)
        except (OSError, ValueError) as error:
            QMessageBox.warning(self, self.tr("Cannot export"), str(error))
            return
        QMessageBox.information(
            self,
            self.tr("3MF exported"),
            self.tr("Saved {0}. Open it in Bambu Studio or Orca Slicer and slice it.").format(
                out.name
            ),
        )
