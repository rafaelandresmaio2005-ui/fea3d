"""Supports, loads and the analysis of the open object (pedido 18).

The faces come from the 3D view: a click selects the face around the triangle clicked
(neighbours whose normals differ by less than 20 degrees, as in the face picker of
pedido 04), Shift+click adds or removes faces. With faces selected, a button turns them
into a fixed or sliding support, a force (three components) or a pressure, with values
in the display units of the preferences. "Calculate" sends the load case to the compute
process (pedido 16); progress shows below, and the run can be cancelled.
"""

import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from PySide6.QtCore import QEvent, QTimer, Signal
from PySide6.QtWidgets import (
    QComboBox,
    QDoubleSpinBox,
    QFormLayout,
    QGridLayout,
    QGroupBox,
    QHBoxLayout,
    QLabel,
    QListWidget,
    QListWidgetItem,
    QProgressBar,
    QPushButton,
    QVBoxLayout,
    QWidget,
)

from fea3d.compute.executor import ComputeJob, JobState
from fea3d.compute.pipeline import AnalysisRequest
from fea3d.core.schemas.loads import (
    FixedSupport,
    ForceLoad,
    LoadCase,
    PressureLoad,
    SlidingSupport,
)
from fea3d.ui.preferences import Preferences

SUPPORT_KINDS = ("fixed", "sliding")
LOAD_KINDS = ("force", "pressure")


@dataclass
class LoadItem:
    kind: str  # fixed, sliding, force, pressure
    name: str
    triangles: np.ndarray
    value: tuple[float, float, float] | float | None = None  # internal units

    def schema(self):
        faces = tuple(int(t) for t in self.triangles)
        if self.kind == "fixed":
            return FixedSupport(name=self.name, faces=faces)
        if self.kind == "sliding":
            return SlidingSupport(name=self.name, faces=faces)
        if self.kind == "force":
            return ForceLoad(name=self.name, faces=faces, force=tuple(self.value))
        return PressureLoad(name=self.name, faces=faces, pressure=float(self.value))


class LoadCasePanel(QWidget):
    #: The analysis finished; its results folder.
    finished = Signal(str)
    #: The comparison of orientations finished; its folder.
    compared = Signal(str)
    #: Items changed: (triangles, kind) of every item, for the 3D view.
    items_changed = Signal()

    def __init__(self, parent=None):
        super().__init__(parent)
        self.items: list[LoadItem] = []
        self.selection = np.zeros(0, dtype=np.int64)
        self.selection_area = 0.0
        self.preferences = Preferences()
        self.project: Path | None = None
        self.object_id: int | None = None
        self.results_root: Path | None = None  # default: next to the 3MF
        self.rve_voxels_per_line = 4.0
        self.job: ComputeJob | None = None
        self._destination: Path | None = None
        self._timer = QTimer(self)
        self._timer.setInterval(200)
        self._timer.timeout.connect(self._poll)
        self._counters = dict.fromkeys(SUPPORT_KINDS + LOAD_KINDS, 0)

        layout = QVBoxLayout(self)
        self.selection_label = QLabel()
        layout.addWidget(self.selection_label)

        self.add_box = QGroupBox()
        grid = QGridLayout(self.add_box)
        self.fixed_button = QPushButton()
        self.sliding_button = QPushButton()
        self.fixed_button.clicked.connect(lambda: self.add_item("fixed"))
        self.sliding_button.clicked.connect(lambda: self.add_item("sliding"))
        grid.addWidget(self.fixed_button, 0, 0)
        grid.addWidget(self.sliding_button, 0, 1)
        self.force = [self._spin(-1e7, 1e7) for _ in range(3)]
        force_row = QHBoxLayout()
        for spin in self.force:
            force_row.addWidget(spin)
        self.force_button = QPushButton()
        self.force_button.clicked.connect(lambda: self.add_item("force"))
        grid.addLayout(force_row, 1, 0, 1, 2)
        grid.addWidget(self.force_button, 2, 0, 1, 2)
        self.pressure = self._spin(-1e6, 1e6)
        self.pressure_button = QPushButton()
        self.pressure_button.clicked.connect(lambda: self.add_item("pressure"))
        grid.addWidget(self.pressure, 3, 0)
        grid.addWidget(self.pressure_button, 3, 1)
        layout.addWidget(self.add_box)

        self.list = QListWidget()
        layout.addWidget(self.list)
        self.remove_button = QPushButton()
        self.remove_button.clicked.connect(self.remove_selected)
        layout.addWidget(self.remove_button)

        self.analysis_box = QGroupBox()
        form = QFormLayout(self.analysis_box)
        self.material = QComboBox()
        self.element_size = self._spin(0.2, 50)
        self.element_size.setValue(2.0)
        self.material_label, self.size_label = QLabel(), QLabel()
        form.addRow(self.material_label, self.material)
        form.addRow(self.size_label, self.element_size)
        layout.addWidget(self.analysis_box)

        buttons = QHBoxLayout()
        self.run_button = QPushButton()
        self.run_button.clicked.connect(self.run)
        self.cancel_button = QPushButton()
        self.cancel_button.clicked.connect(self.cancel)
        self.compare_button = QPushButton()
        self.compare_button.clicked.connect(self.compare)
        buttons.addWidget(self.run_button)
        buttons.addWidget(self.compare_button)
        buttons.addWidget(self.cancel_button)
        layout.addLayout(buttons)
        self.progress = QProgressBar()
        self.progress.setRange(0, 100)
        self.status = QLabel()
        self.status.setWordWrap(True)
        layout.addWidget(self.progress)
        layout.addWidget(self.status)
        layout.addStretch()
        self._load_materials()
        self.retranslate()
        self._update()

    @staticmethod
    def _spin(low: float, high: float) -> QDoubleSpinBox:
        spin = QDoubleSpinBox()
        spin.setRange(low, high)
        spin.setMinimumWidth(60)  # the range would make it as wide as 10 digits
        spin.setDecimals(3)
        return spin

    def _load_materials(self) -> None:
        from fea3d.core.materials.library import load_library

        for material in load_library():
            self.material.addItem(material.name, material.id)

    def retranslate(self) -> None:
        self.add_box.setTitle(self.tr("Add to the selected faces"))
        self.fixed_button.setText(self.tr("Fixed support"))
        self.sliding_button.setText(self.tr("Sliding support"))
        self.force_button.setText(self.tr("Force"))
        self.pressure_button.setText(self.tr("Pressure"))
        self.remove_button.setText(self.tr("Remove"))
        self.analysis_box.setTitle(self.tr("Analysis"))
        self.material_label.setText(self.tr("Material"))
        self.size_label.setText(self.tr("Element size"))
        self.run_button.setText(self.tr("Calculate"))
        self.compare_button.setText(self.tr("Compare 6 orientations"))
        self.cancel_button.setText(self.tr("Cancel"))
        for spin, axis in zip(self.force, "xyz", strict=True):
            spin.setToolTip(self.tr("Force along {0}").format(axis))
        self.set_preferences(self.preferences)
        self._update()

    def changeEvent(self, event) -> None:
        if event.type() == QEvent.Type.LanguageChange:
            self.retranslate()
        super().changeEvent(event)

    def set_preferences(self, preferences: Preferences) -> None:
        self.preferences = preferences
        for spin in self.force:
            spin.setSuffix(f" {preferences.units['force']}")
        self.pressure.setSuffix(f" {preferences.units['stress']}")
        self.element_size.setSuffix(" mm")

    def set_object(self, project: str | Path | None, object_id: int | None) -> None:
        self.project = None if project is None else Path(project)
        self.object_id = object_id
        self.items.clear()
        self._counters = dict.fromkeys(self._counters, 0)
        self.set_selection(np.zeros(0, dtype=np.int64), 0.0)

    def set_selection(self, triangles: np.ndarray, area: float) -> None:
        self.selection = np.asarray(triangles, dtype=np.int64)
        self.selection_area = area
        self._update()

    def add_item(self, kind: str) -> LoadItem | None:
        if self.selection.size == 0:
            return None
        self._counters[kind] += 1
        names = {
            "fixed": self.tr("Fixed support"),
            "sliding": self.tr("Sliding support"),
            "force": self.tr("Force"),
            "pressure": self.tr("Pressure"),
        }
        value = None
        if kind == "force":
            value = tuple(self.preferences.from_display(s.value(), "force") for s in self.force)
        elif kind == "pressure":
            value = self.preferences.from_display(self.pressure.value(), "stress")
        item = LoadItem(kind, f"{names[kind]} {self._counters[kind]}", self.selection.copy(), value)
        self.items.append(item)
        self._update()
        self.items_changed.emit()
        return item

    def remove_selected(self) -> None:
        row = self.list.currentRow()
        if 0 <= row < len(self.items):
            del self.items[row]
            self._update()
            self.items_changed.emit()

    def load_case(self) -> LoadCase:
        supports = [i.schema() for i in self.items if i.kind in SUPPORT_KINDS]
        loads = [i.schema() for i in self.items if i.kind in LOAD_KINDS]
        return LoadCase(name="load case 1", supports=tuple(supports), loads=tuple(loads))

    def _describe(self, item: LoadItem) -> str:
        faces = self.tr("{0} triangles").format(len(item.triangles))
        if item.kind == "force":
            values = ", ".join(self.preferences.format(v, "force", 3) for v in item.value)
            return f"{item.name}: ({values}) - {faces}"
        if item.kind == "pressure":
            return f"{item.name}: {self.preferences.format(item.value, 'stress', 3)} - {faces}"
        return f"{item.name} - {faces}"

    def _update(self) -> None:
        has_selection = self.selection.size > 0
        for button in (
            self.fixed_button,
            self.sliding_button,
            self.force_button,
            self.pressure_button,
        ):
            button.setEnabled(has_selection and self.object_id is not None)
        if has_selection:
            area = self.preferences.format(self.selection_area, "length", 4).split()[0]
            unit = self.preferences.units["length"]
            self.selection_label.setText(
                self.tr("Selected: {0} triangles, {1} {2}²").format(self.selection.size, area, unit)
            )
        else:
            self.selection_label.setText(self.tr("Click faces of the part to select them."))
        self.list.clear()
        for item in self.items:
            QListWidgetItem(self._describe(item), self.list)
        running = self.job is not None and self.job.state is JobState.RUNNING
        ready = (
            self.object_id is not None
            and any(i.kind in SUPPORT_KINDS for i in self.items)
            and any(i.kind in LOAD_KINDS for i in self.items)
        )
        self.run_button.setEnabled(ready and not running)
        self.compare_button.setEnabled(ready and not running)
        self.cancel_button.setEnabled(running)
        self.remove_button.setEnabled(bool(self.items) and not running)

    # ----- running -----

    def request(self) -> AnalysisRequest:
        return AnalysisRequest(
            project_3mf=str(self.project),
            object=str(self.object_id),
            material=self.material.currentData(),
            load_case=self.load_case(),
            edge_length=self.element_size.value(),
            rve_voxels_per_line=self.rve_voxels_per_line,
        )

    def run(self) -> bool:
        if self.project is None or self.object_id is None:
            return False
        root = self.results_root or self.project.parent / f"{self.project.stem} FEA3D"
        self._destination = root / time.strftime("%Y%m%d-%H%M%S")
        self.job = ComputeJob(self.request(), self._destination)
        self.job.start()
        self.progress.setValue(0)
        self.status.setText(self.tr("Calculating…"))
        self._timer.start()
        self._update()
        return True

    def compare(self) -> bool:
        """The same analysis in the six orientations (pedido 20)."""
        from fea3d.compute.compare import ComparisonJob

        if self.project is None or self.object_id is None:
            return False
        root = self.results_root or self.project.parent / f"{self.project.stem} FEA3D"
        self._destination = root / (time.strftime("%Y%m%d-%H%M%S") + "-orientations")
        self.job = ComparisonJob(self.request(), self._destination)
        self.job.start()
        self.progress.setValue(0)
        self.status.setText(self.tr("Comparing orientations…"))
        self._timer.start()
        self._update()
        return True

    def cancel(self) -> None:
        if self.job is not None:
            self.job.cancel()
            self._poll()

    def _poll(self) -> None:
        if self.job is None:
            return
        stages = {
            "read": self.tr("Reading the 3MF"),
            "orient": self.tr("Orienting the part"),
            "regions": self.tr("Walls, top/bottom and infill"),
            "mesh": self.tr("Meshing"),
            "materials": self.tr("Materials and infill"),
            "solve": self.tr("Solving"),
            "safety": self.tr("Safety factor"),
            "write": self.tr("Writing the results"),
            "done": self.tr("Done"),
        }
        for event in self.job.poll():
            if event.kind == "progress":
                self.progress.setValue(round(100 * event.fraction))
                stage = event.data.get("stage", "")
                text = stages.get(stage, stage)
                if "orientation" in event.data:
                    text = f"{event.data['orientation']}: {text}"
                self.status.setText(text)
            elif event.kind == "done" and "best" in event.data:
                self._timer.stop()
                self.progress.setValue(100)
                self.status.setText(self.tr("Orientations compared."))
                self.compared.emit(str(self._destination))
            elif event.kind == "done":
                self._timer.stop()
                self.progress.setValue(100)
                low, nominal, high = (
                    f"{v:.2f}".replace(".", self.preferences.decimal_point())
                    for v in event.data["safety_factor"]
                )
                self.status.setText(
                    self.tr("Done. Safety factor {0} ({1} to {2}).").format(nominal, low, high)
                )
                self.finished.emit(str(self._destination))
            elif event.kind == "error":
                self._timer.stop()
                self.status.setText(self.tr("Failed: {0}").format(event.data["message"]))
            elif event.kind == "cancelled":
                self._timer.stop()
                self.progress.setValue(0)
                self.status.setText(self.tr("Cancelled."))
        self._update()

    def marks(self, n_triangles: int) -> np.ndarray:
        """Per triangle: 0 part, 1 selected, 2 support, 3 load."""
        marks = np.zeros(n_triangles)
        for item in self.items:
            marks[item.triangles] = 2 if item.kind in SUPPORT_KINDS else 3
        marks[self.selection] = 1
        return marks
