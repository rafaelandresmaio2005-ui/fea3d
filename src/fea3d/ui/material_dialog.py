"""Make a material of one's own (a filament's datasheet, values from a paper...).

Starts from a library material, so every field has a sensible value, and shows the
elastic constants (in the bead axes: 1 along the bead, 2 across it, 3 across the
layers), the strengths and the density. It checks that the constants are stable (a
positive definite stiffness) before saving it in the user's library, marked as not
calibrated unless measured on the bench (pedido 36).
"""

from PySide6.QtCore import QEvent, Signal
from PySide6.QtWidgets import (
    QComboBox,
    QDialog,
    QDialogButtonBox,
    QDoubleSpinBox,
    QFormLayout,
    QGridLayout,
    QGroupBox,
    QLabel,
    QLineEdit,
    QMessageBox,
    QVBoxLayout,
)

from fea3d.core.materials.calibration import save_user_material
from fea3d.core.materials.elasticity import stability_problems

ELASTIC = ("E1", "E2", "E3", "G12", "G13", "G23")
POISSON = ("nu12", "nu13", "nu23")
STRENGTHS = ("Xt", "Xc", "Yt", "Yc", "Zt", "Zc", "R", "S", "T")


class MaterialDialog(QDialog):
    #: The id of the material saved.
    saved = Signal(str)

    def __init__(self, materials: dict, parent=None, library_path=None):
        super().__init__(parent)
        self.materials = materials
        self.library_path = library_path
        layout = QVBoxLayout(self)
        top = QFormLayout()
        self.base = QComboBox()
        for material in materials.values():
            self.base.addItem(material.name, material.id)
        self.base.currentIndexChanged.connect(self._fill)
        self.name = QLineEdit()
        self.base_label, self.name_label = QLabel(), QLabel()
        top.addRow(self.base_label, self.base)
        top.addRow(self.name_label, self.name)
        self.density = self._spin(0.5, 3.0, 3, " g/cm³")
        self.density_label = QLabel()
        top.addRow(self.density_label, self.density)
        layout.addLayout(top)

        self.elastic_box = QGroupBox()
        grid = QGridLayout(self.elastic_box)
        self.fields: dict[str, QDoubleSpinBox] = {}
        for k, key in enumerate(ELASTIC):
            spin = self._spin(1.0, 1e6, 0, " MPa")
            self.fields[key] = spin
            grid.addWidget(QLabel(key), k % 3, 2 * (k // 3))
            grid.addWidget(spin, k % 3, 2 * (k // 3) + 1)
        for k, key in enumerate(POISSON):
            spin = self._spin(-0.99, 0.99, 3)
            self.fields[key] = spin
            grid.addWidget(QLabel(key.replace("nu", "ν")), k, 4)
            grid.addWidget(spin, k, 5)
        layout.addWidget(self.elastic_box)

        self.strength_box = QGroupBox()
        grid = QGridLayout(self.strength_box)
        for k, key in enumerate(STRENGTHS):
            spin = self._spin(0.01, 1e5, 1, " MPa")
            self.fields[key] = spin
            grid.addWidget(QLabel(key), k % 3, 2 * (k // 3))
            grid.addWidget(spin, k % 3, 2 * (k // 3) + 1)
        layout.addWidget(self.strength_box)

        self.status = QLabel()
        self.status.setWordWrap(True)
        self.status.setObjectName("check")
        layout.addWidget(self.status)
        self.buttons = QDialogButtonBox(
            QDialogButtonBox.StandardButton.Save | QDialogButtonBox.StandardButton.Cancel
        )
        self.buttons.accepted.connect(self.save)
        self.buttons.rejected.connect(self.reject)
        layout.addWidget(self.buttons)
        for spin in self.fields.values():
            spin.valueChanged.connect(self._check)
        self.name.textChanged.connect(self._check)
        self.retranslate()
        self._fill()

    @staticmethod
    def _spin(low: float, high: float, decimals: int, suffix: str = "") -> QDoubleSpinBox:
        spin = QDoubleSpinBox()
        spin.setRange(low, high)
        spin.setDecimals(decimals)
        spin.setSuffix(suffix)
        return spin

    def retranslate(self) -> None:
        self.setWindowTitle(self.tr("New material"))
        self.base_label.setText(self.tr("Start from"))
        self.name_label.setText(self.tr("Name"))
        self.name.setPlaceholderText(self.tr("e.g. PETG, brand X, from its datasheet"))
        self.density_label.setText(self.tr("Density"))
        self.elastic_box.setTitle(self.tr("Elasticity (1 along the bead, 2 across, 3 in Z)"))
        self.strength_box.setTitle(
            self.tr("Strength (t tension, c compression; R, S, T shear 23, 13, 12)")
        )
        self._check()

    def changeEvent(self, event) -> None:
        if event.type() == QEvent.Type.LanguageChange:
            self.retranslate()
        super().changeEvent(event)

    def _fill(self, *_) -> None:
        base = self.materials[self.base.currentData()]
        values = {**base.elasticity.model_dump(), **base.strength.model_dump()}
        for key, spin in self.fields.items():
            spin.blockSignals(True)
            spin.setValue(float(values[key]))
            spin.blockSignals(False)
        self.density.setValue(base.density * 1e9)  # t/mm³ -> g/cm³
        self._check()

    def material(self):
        base = self.materials[self.base.currentData()]
        name = self.name.text().strip()
        new_id = "".join(c if c.isalnum() else "_" for c in name.lower()).strip("_")
        elastic = type(base.elasticity)(**{k: self.fields[k].value() for k in ELASTIC + POISSON})
        strength = type(base.strength)(**{k: self.fields[k].value() for k in STRENGTHS})
        return base.model_copy(
            update={
                "id": new_id or "custom",
                "name": name,
                "calibrated": False,
                "calibration": None,
                "density": self.density.value() * 1e-9,
                "elasticity": elastic,
                "strength": strength,
            }
        )

    def problems(self) -> list[str]:
        if not self.name.text().strip():
            return [self.tr("Give the material a name.")]
        if hasattr(self, "fields") and len(self.fields) == len(ELASTIC + POISSON + STRENGTHS):
            base = self.materials[self.base.currentData()]
            elastic = type(base.elasticity)(
                **{k: self.fields[k].value() for k in ELASTIC + POISSON}
            )
            if found := stability_problems(elastic):
                return [self.tr("These constants are not physical: {0}").format("; ".join(found))]
        return []

    def _check(self, *_) -> None:
        if not hasattr(self, "buttons"):
            return
        problems = self.problems()
        self.status.setText(problems[0] if problems else "")
        self.buttons.button(QDialogButtonBox.StandardButton.Save).setEnabled(not problems)

    def save(self) -> None:
        if self.problems():
            return
        material = self.material()
        try:
            save_user_material(material, self.library_path)
        except (OSError, ValueError) as error:
            QMessageBox.warning(self, self.tr("Cannot save"), str(error))
            return
        self.saved.emit(material.id)
        self.accept()
