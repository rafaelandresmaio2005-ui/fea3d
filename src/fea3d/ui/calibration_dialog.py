"""Calibrate a material from the bench's tests (pedido 36): the assistant.

Choose the material to start from, the specimen's size, and the test files (CSV from
``fea3d-tests record``) for each direction: along the bead, across it in the layer, and
across the layers. The dialog shows each set's mean modulus and characteristic strength
as soon as files are chosen, and saves the calibrated material in the user's library,
where the material list finds it.
"""

from pathlib import Path

from PySide6.QtCore import QEvent, Signal
from PySide6.QtWidgets import (
    QComboBox,
    QDialog,
    QDialogButtonBox,
    QDoubleSpinBox,
    QFileDialog,
    QFormLayout,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QMessageBox,
    QPushButton,
    QWidget,
)

from fea3d.core.materials.calibration import calibrate, save_user_material
from fea3d.core.schemas.material import ReductionFactors


class CalibrationDialog(QDialog):
    #: The id of the material saved.
    saved = Signal(str)

    def __init__(self, materials: dict, parent=None, library_path: Path | None = None):
        super().__init__(parent)
        self.materials = materials
        self.library_path = library_path
        self.files: dict[str, list[Path]] = {"1": [], "2": [], "3": []}
        self.results: dict[str, list] = {}
        form = QFormLayout(self)
        self.intro = QLabel()
        self.intro.setWordWrap(True)
        form.addRow(self.intro)
        self.base = QComboBox()
        for material in materials.values():
            self.base.addItem(material.name, material.id)
        self.base_label = QLabel()
        form.addRow(self.base_label, self.base)
        self.name = QLineEdit()
        self.name_label = QLabel()
        form.addRow(self.name_label, self.name)
        self.width = self._spin(5.0)
        self.thickness = self._spin(2.0)
        self.gauge = self._spin(25.0)
        self.size_label = QLabel()
        size = QHBoxLayout()
        for spin in (self.width, self.thickness, self.gauge):
            spin.valueChanged.connect(self._analyse)
            size.addWidget(spin)
        holder = QWidget()
        holder.setLayout(size)
        form.addRow(self.size_label, holder)
        self.rows: dict[str, tuple[QLabel, QPushButton, QLabel]] = {}
        for direction in ("1", "2", "3"):
            caption, button, summary = QLabel(), QPushButton(), QLabel()
            summary.setObjectName("muted")
            button.clicked.connect(lambda _=False, d=direction: self._choose(d))
            row = QHBoxLayout()
            row.addWidget(button)
            row.addWidget(summary, 1)
            holder = QWidget()
            holder.setLayout(row)
            form.addRow(caption, holder)
            self.rows[direction] = (caption, button, summary)
        self.long_term = self._spin(1.0, 0.1, 1.0, 2)
        self.ageing = self._spin(1.0, 0.1, 1.0, 2)
        self.long_term_label, self.ageing_label = QLabel(), QLabel()
        form.addRow(self.long_term_label, self.long_term)
        form.addRow(self.ageing_label, self.ageing)
        self.status = QLabel()
        self.status.setWordWrap(True)
        form.addRow(self.status)
        self.buttons = QDialogButtonBox(
            QDialogButtonBox.StandardButton.Save | QDialogButtonBox.StandardButton.Cancel
        )
        self.buttons.accepted.connect(self.save)
        self.buttons.rejected.connect(self.reject)
        form.addRow(self.buttons)
        self.retranslate()
        self._analyse()

    @staticmethod
    def _spin(value: float, low: float = 0.1, high: float = 500.0, decimals: int = 2):
        spin = QDoubleSpinBox()
        spin.setRange(low, high)
        spin.setDecimals(decimals)
        spin.setValue(value)
        return spin

    def retranslate(self) -> None:
        self.setWindowTitle(self.tr("Calibrate a material"))
        self.intro.setText(
            self.tr(
                "Choose the tensile tests of each direction (CSV files recorded on the "
                "bench). With 3 or more specimens per direction the material counts as "
                "calibrated, with its characteristic strengths."
            )
        )
        self.base_label.setText(self.tr("Start from"))
        self.name_label.setText(self.tr("Name"))
        self.name.setPlaceholderText(self.tr("e.g. PLA, my brand, black"))
        self.size_label.setText(self.tr("Width, thickness, gauge (mm)"))
        captions = {
            "1": self.tr("Along the bead"),
            "2": self.tr("Across the bead"),
            "3": self.tr("Across the layers (Z)"),
        }
        for direction, (caption, button, _) in self.rows.items():
            caption.setText(captions[direction])
            button.setText(self.tr("Tests…"))
        self.long_term_label.setText(self.tr("Long-term load factor"))
        self.ageing_label.setText(self.tr("Ageing factor"))
        self._analyse()

    def changeEvent(self, event) -> None:
        if event.type() == QEvent.Type.LanguageChange:
            self.retranslate()
        super().changeEvent(event)

    def _choose(self, direction: str) -> None:
        paths, _ = QFileDialog.getOpenFileNames(
            self, self.tr("Tensile tests"), "", self.tr("Tests (*.csv)")
        )
        if paths:
            self.set_files(direction, paths)

    def set_files(self, direction: str, paths) -> None:
        self.files[direction] = [Path(p) for p in paths]
        self._analyse()

    def specimen(self):
        from fea3d.lab.analysis import Specimen

        return Specimen(self.width.value(), self.thickness.value(), self.gauge.value())

    def _analyse(self, *_) -> None:
        from fea3d.lab.analysis import analyse, read_test, statistic

        if not hasattr(self, "status"):
            return
        self.results = {}
        problems = []
        for direction, paths in self.files.items():
            summary = self.rows[direction][2]
            if not paths:
                summary.setText(self.tr("no tests"))
                continue
            try:
                results = [analyse(*read_test(p), self.specimen(), name=p.stem) for p in paths]
            except (OSError, ValueError, KeyError) as error:
                summary.setText(str(error))
                problems.append(str(error))
                continue
            self.results[direction] = results
            moduli = statistic([r.modulus for r in results])
            strengths = statistic([r.strength for r in results])
            text = self.tr("{0} tests: E {1:.0f} MPa, strength {2:.1f} MPa").format(
                len(results), moduli.mean, strengths.mean
            )
            if strengths.count >= 3:
                text += self.tr(" (characteristic {0:.1f})").format(strengths.characteristic)
            summary.setText(text)
        ready = bool(self.results) and not problems
        self.buttons.button(QDialogButtonBox.StandardButton.Save).setEnabled(ready)
        self.status.setText("" if ready else self.tr("Choose the tests of at least one direction."))

    def material(self):
        base = self.materials[self.base.currentData()]
        name = self.name.text().strip() or base.name + " " + self.tr("(calibrated)")
        new_id = "".join(c if c.isalnum() else "_" for c in name.lower()).strip("_") or "calibrated"
        return calibrate(
            base,
            self.results,
            new_id,
            name,
            ReductionFactors(long_term=self.long_term.value(), ageing=self.ageing.value()),
            source=", ".join(p.name for paths in self.files.values() for p in paths),
        )

    def save(self) -> None:
        try:
            material = self.material()
            save_user_material(material, self.library_path)
        except (OSError, ValueError) as error:
            QMessageBox.warning(self, self.tr("Cannot save"), str(error))
            return
        self.saved.emit(material.id)
        self.accept()
