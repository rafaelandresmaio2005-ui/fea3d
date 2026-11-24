"""The dialog that makes or edits one support or load, over the 3D view.

As in CAD simulation tools: the dialog opens with its faces field active, every click on
the part picks faces for it (Shift adds or removes), then come the values of its kind:

- **Fixed support:** which displacements are held (Ux, Uy, Uz; all three clamp);
- **Sliding support:** nothing more, the faces may slide along themselves;
- **Force:** the direction, normal to the faces (pushing in; "Flip" pulls) or a vector
  x, y, z, and the value;
- **Pressure:** the value, normal to the faces, positive pushing in.

Arrows and symbols show on the part while the values change. OK makes (or changes) the
item, Cancel leaves everything as it was. The dialog is a small tool window kept at the
top right of the 3D view, so it shows above the OpenGL view on every platform.
"""

import numpy as np
from PySide6.QtCore import QEvent, Qt, Signal
from PySide6.QtWidgets import (
    QButtonGroup,
    QCheckBox,
    QDoubleSpinBox,
    QFrame,
    QHBoxLayout,
    QLabel,
    QPushButton,
    QToolButton,
    QVBoxLayout,
    QWidget,
)

from fea3d.ui.icons import icon
from fea3d.ui.load_panel import KIND_COLOURS, KIND_ICONS, LoadCasePanel, LoadItem


class ConditionDialog(QFrame):
    """Makes a new support or load (``start``) or changes one (``edit``)."""

    #: The values changed: redraw the preview on the part.
    preview_changed = Signal()
    #: OK or Cancel: the dialog closed (True when something was made or changed).
    closed = Signal(bool)

    def __init__(self, panel: LoadCasePanel, parent: QWidget | None = None):
        super().__init__(parent, Qt.WindowType.Tool | Qt.WindowType.FramelessWindowHint)
        self.panel = panel
        self.kind = "fixed"
        self.item: LoadItem | None = None
        self._active = False
        self.setObjectName("conditionDialog")
        self.setFrameShape(QFrame.Shape.StyledPanel)
        self.setFixedWidth(280)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(12, 10, 12, 10)
        layout.setSpacing(8)

        header = QHBoxLayout()
        self.kind_icon = QLabel()
        self.title = QLabel()
        self.title.setObjectName("dialogTitle")
        header.addWidget(self.kind_icon)
        header.addWidget(self.title, 1)
        layout.addLayout(header)

        self.faces_caption = QLabel()
        layout.addWidget(self.faces_caption)
        faces_row = QFrame()
        faces_row.setObjectName("facesField")
        row = QHBoxLayout(faces_row)
        row.setContentsMargins(8, 4, 4, 4)
        self.faces_label = QLabel()
        self.clear_faces = QToolButton()
        self.clear_faces.setText("✕")
        self.clear_faces.setAutoRaise(True)
        self.clear_faces.clicked.connect(self._clear_faces)
        row.addWidget(self.faces_label, 1)
        row.addWidget(self.clear_faces)
        layout.addWidget(faces_row)

        # Fixed: the held axes.
        self.axes_box = QWidget()
        axes = QHBoxLayout(self.axes_box)
        axes.setContentsMargins(0, 0, 0, 0)
        self.axes_caption = QLabel()
        axes.addWidget(self.axes_caption)
        self.axis_checks = [QCheckBox(f"U{a}") for a in "xyz"]
        for check in self.axis_checks:
            check.setChecked(True)
            check.toggled.connect(self._changed)
            axes.addWidget(check)
        axes.addStretch()
        layout.addWidget(self.axes_box)

        self.sliding_note = QLabel()
        self.sliding_note.setWordWrap(True)
        layout.addWidget(self.sliding_note)

        # Force: direction and value.
        self.direction_box = QWidget()
        direction = QVBoxLayout(self.direction_box)
        direction.setContentsMargins(0, 0, 0, 0)
        self.direction_caption = QLabel()
        direction.addWidget(self.direction_caption)
        choices = QHBoxLayout()
        self.normal_button = QPushButton()
        self.vector_button = QPushButton()
        self.direction_group = QButtonGroup(self)
        for button in (self.normal_button, self.vector_button):
            button.setCheckable(True)
            button.setObjectName("segment")
            self.direction_group.addButton(button)
            choices.addWidget(button)
        self.normal_button.setChecked(True)
        self.direction_group.buttonToggled.connect(self._changed)
        direction.addLayout(choices)
        layout.addWidget(self.direction_box)

        self.value_box = QWidget()
        value = QHBoxLayout(self.value_box)
        value.setContentsMargins(0, 0, 0, 0)
        self.value_caption = QLabel()
        self.magnitude = self._spin()
        self.flip_button = QPushButton()
        self.flip_button.setCheckable(True)
        self.flip_button.toggled.connect(self._changed)
        value.addWidget(self.value_caption)
        value.addWidget(self.magnitude, 1)
        value.addWidget(self.flip_button)
        layout.addWidget(self.value_box)

        self.vector_box = QWidget()
        vector = QHBoxLayout(self.vector_box)
        vector.setContentsMargins(0, 0, 0, 0)
        self.vector = []
        for axis in "xyz":
            spin = self._spin(signed=True)
            spin.setPrefix(f"{axis} ")
            self.vector.append(spin)
            vector.addWidget(spin)
        layout.addWidget(self.vector_box)

        self.hint = QLabel()
        self.hint.setWordWrap(True)
        self.hint.setObjectName("hint")
        layout.addWidget(self.hint)

        buttons = QHBoxLayout()
        buttons.addStretch()
        self.cancel_button = QPushButton()
        self.cancel_button.clicked.connect(self.cancel)
        self.ok_button = QPushButton()
        self.ok_button.setObjectName("primary")
        self.ok_button.setDefault(True)
        self.ok_button.clicked.connect(self.accept)
        buttons.addWidget(self.cancel_button)
        buttons.addWidget(self.ok_button)
        layout.addLayout(buttons)

        panel.items_changed.connect(self.refresh)
        self.retranslate()
        self.hide()

    def _spin(self, signed: bool = False) -> QDoubleSpinBox:
        spin = QDoubleSpinBox()
        spin.setRange(-1e7 if signed else 0.0, 1e7)
        spin.setDecimals(3)
        spin.setMinimumWidth(60)
        spin.valueChanged.connect(self._changed)
        return spin

    # ----- texts -----

    def retranslate(self) -> None:
        self.faces_caption.setText(self.tr("Faces"))
        self.axes_caption.setText(self.tr("Hold"))
        self.sliding_note.setText(
            self.tr("The faces cannot move through themselves, but can slide along them.")
        )
        self.direction_caption.setText(self.tr("Direction"))
        self.normal_button.setText(self.tr("Normal to the faces"))
        self.vector_button.setText(self.tr("x, y, z"))
        self.value_caption.setText(self.tr("Value"))
        self.flip_button.setText(self.tr("Flip"))
        self.flip_button.setToolTip(self.tr("Pull instead of push"))
        self.clear_faces.setToolTip(self.tr("Clear the faces"))
        self.cancel_button.setText(self.tr("Cancel"))
        self.ok_button.setText(self.tr("OK"))
        if self._active:
            self.refresh()

    def changeEvent(self, event) -> None:
        if event.type() == QEvent.Type.LanguageChange:
            self.retranslate()
        super().changeEvent(event)

    # ----- opening and closing -----

    def start(self, kind: str) -> None:
        """A new support or load of ``kind``, on the faces already picked (if any)."""
        self.kind, self.item = kind, None
        for check in self.axis_checks:
            check.setChecked(True)
        self.normal_button.setChecked(True)
        self.flip_button.setChecked(False)
        self.magnitude.setValue(0.0)
        for spin in self.vector:
            spin.setValue(0.0)
        self._open()

    def edit(self, item: LoadItem) -> None:
        """Change ``item``: its faces become the picked ones and its values are shown."""
        self.kind, self.item = item.kind, item
        for check, held in zip(self.axis_checks, item.axes, strict=True):
            check.setChecked(held)
        prefs = self.panel.preferences
        if item.kind == "force":
            normal = item.direction == "normal"
            (self.normal_button if normal else self.vector_button).setChecked(True)
            magnitude = prefs.to_display(item.magnitude, "force")
            self.magnitude.setValue(abs(magnitude))
            self.flip_button.setChecked(magnitude < 0)
            for spin, v in zip(self.vector, item.value, strict=True):
                spin.setValue(prefs.to_display(v, "force"))
        elif item.kind == "pressure":
            pressure = prefs.to_display(item.value, "stress")
            self.magnitude.setValue(abs(pressure))
            self.flip_button.setChecked(pressure < 0)
        self._open()

    def _open(self) -> None:
        self._active = True
        self.refresh()
        self.show()
        self.raise_()
        self.preview_changed.emit()

    def accept(self) -> None:
        if not self.ok_button.isEnabled():
            return
        values = self.values()
        if self.item is None:
            self.panel.add_item(self.kind, **values)
        else:
            self.panel.update_item(self.item, triangles=self.panel.selection, **values)
        self.item = None
        self._active = False
        self.hide()
        self.closed.emit(True)

    def cancel(self) -> None:
        self.item = None
        self._active = False
        self.hide()
        self.closed.emit(False)

    @property
    def active(self) -> bool:
        """Open: making or changing an item (whether or not the OS shows the window)."""
        return self._active

    # ----- values -----

    def values(self) -> dict:
        """Keyword arguments for :meth:`LoadCasePanel.add_item` (display units)."""
        sign = -1.0 if self.flip_button.isChecked() else 1.0
        if self.kind == "fixed":
            return {"axes": tuple(c.isChecked() for c in self.axis_checks)}
        if self.kind == "force":
            if self.normal_button.isChecked():
                return {"value": sign * self.magnitude.value(), "direction": "normal"}
            return {"value": tuple(s.value() for s in self.vector), "direction": "vector"}
        if self.kind == "pressure":
            return {"value": sign * self.magnitude.value()}
        return {}

    def preview_vector(self) -> np.ndarray | None:
        """The force (or pressure) direction to draw, internal units, None for supports."""
        if self.kind == "force":
            values = self.values()
            if values["direction"] == "normal":
                return -values["value"] * self.panel.faces_normal(self.panel.selection)
            return np.array(values["value"], dtype=float)
        if self.kind == "pressure":
            return -self.values()["value"] * self.panel.faces_normal(self.panel.selection)
        return None

    def _clear_faces(self) -> None:
        self.panel.set_selection(np.zeros(0, dtype=np.int64), 0.0)
        self.panel.items_changed.emit()

    def _changed(self, *_) -> None:
        if self._active:
            self.refresh()
            self.preview_changed.emit()

    def refresh(self) -> None:
        names = self.panel.kind_names()
        title = names[self.kind]
        if self.item is not None:
            title = self.tr("Edit {0}").format(self.item.name)
        self.title.setText(title)
        self.kind_icon.setPixmap(
            icon(KIND_ICONS[self.kind], KIND_COLOURS[self.kind], size=20).pixmap(20, 20)
        )
        count = int(self.panel.selection.size)
        if count:
            self.faces_label.setText(self.tr("{0} triangles picked").format(count))
        else:
            self.faces_label.setText(self.tr("Click faces of the part"))
        self.clear_faces.setVisible(count > 0)
        is_force = self.kind == "force"
        normal = self.normal_button.isChecked()
        self.axes_box.setVisible(self.kind == "fixed")
        self.sliding_note.setVisible(self.kind == "sliding")
        self.direction_box.setVisible(is_force)
        self.value_box.setVisible(self.kind == "pressure" or (is_force and normal))
        self.vector_box.setVisible(is_force and not normal)
        prefs = self.panel.preferences
        unit = prefs.units["stress" if self.kind == "pressure" else "force"]
        self.magnitude.setSuffix(f" {unit}")
        for spin in self.vector:
            spin.setSuffix(f" {unit}")
        problem = None
        if not count:
            problem = self.tr("Pick at least one face.")
        elif self.kind == "fixed" and not any(c.isChecked() for c in self.axis_checks):
            problem = self.tr("Hold at least one axis.")
        elif self.kind in ("force", "pressure"):
            vector = self.preview_vector()
            if vector is None or not np.any(vector):
                problem = self.tr("Type a value.")
        self.hint.setText(problem or "")
        self.hint.setVisible(problem is not None)
        self.ok_button.setEnabled(problem is None)
        self.adjustSize()
