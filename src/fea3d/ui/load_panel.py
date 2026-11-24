"""The study of the open object: supports, loads, material, and running the analysis.

Supports and loads are made in the way of the CAD simulation tools: Supports or Loads in
the top bar opens a dialog over the 3D view (:mod:`fea3d.ui.conditions`) where the faces
are picked and the values typed. Here they are listed in a tree (Material, Supports,
Loads) where a double click edits one again and the right button suppresses or deletes
it. Values are typed in the display units of the preferences and kept internally in N
and MPa. "Calculate" (pedido 18, now in the top bar) sends the load case to the compute
process (pedido 16); progress shows below, and the run can be cancelled.
"""

import time
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
from PySide6.QtCore import QEvent, Qt, QTimer, Signal
from PySide6.QtWidgets import (
    QComboBox,
    QDoubleSpinBox,
    QHBoxLayout,
    QLabel,
    QMenu,
    QProgressBar,
    QPushButton,
    QSpinBox,
    QTreeWidget,
    QTreeWidgetItem,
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
from fea3d.ui.icons import icon
from fea3d.ui.preferences import Preferences
from fea3d.ui.sidebar import ParameterRow, ParameterSearch, SettingsBox

SUPPORT_KINDS = ("fixed", "sliding")
LOAD_KINDS = ("force", "pressure")
_ITEM_ROLE = Qt.ItemDataRole.UserRole
KIND_ICONS = {"fixed": "anchor", "sliding": "rollers", "force": "arrow", "pressure": "pressure"}
KIND_COLOURS = {"fixed": "#2f80ed", "sliding": "#2f80ed", "force": "#d01b1b", "pressure": "#d01b1b"}


@dataclass
class LoadItem:
    kind: str  # fixed, sliding, force, pressure
    name: str
    triangles: np.ndarray
    value: tuple[float, float, float] | float | None = None  # internal units
    #: fixed: which of Ux, Uy, Uz are held.
    axes: tuple[bool, bool, bool] = (True, True, True)
    #: force: "normal" (value = magnitude pushing into the faces) or "vector".
    direction: str = "vector"
    magnitude: float = 0.0  # N, for a force normal to the faces
    suppressed: bool = False
    uid: int = field(default=0)

    def schema(self):
        faces = tuple(int(t) for t in self.triangles)
        if self.kind == "fixed":
            return FixedSupport(name=self.name, faces=faces, axes=self.axes)
        if self.kind == "sliding":
            return SlidingSupport(name=self.name, faces=faces)
        if self.kind == "force":
            return ForceLoad(name=self.name, faces=faces, force=tuple(self.value))
        return PressureLoad(name=self.name, faces=faces, pressure=float(self.value))

    @property
    def is_support(self) -> bool:
        return self.kind in SUPPORT_KINDS


class LoadCasePanel(QWidget):
    #: The analysis finished; its results folder.
    finished = Signal(str)
    #: The comparison of orientations finished; its folder.
    compared = Signal(str)
    #: Items changed (added, edited, suppressed, deleted), for the 3D view.
    items_changed = Signal()
    #: Asks the window to edit an item again (double click or Edit in the tree).
    edit_requested = Signal(object)
    #: The item picked in the tree (None when none), to light up its faces.
    highlighted = Signal(object)
    #: The analysis failed; the message.
    failed = Signal(str)

    def __init__(self, parent=None):
        super().__init__(parent)
        self.items: list[LoadItem] = []
        self.selection = np.zeros(0, dtype=np.int64)
        self.selection_area = 0.0
        self.preferences = Preferences()
        self.project: Path | None = None
        self.object_id: int | None = None
        #: The part's surface (trimesh), for normals and areas of the picked faces.
        self.surface = None
        self.results_root: Path | None = None  # default: next to the 3MF
        self.rve_voxels_per_line = 4.0
        self.job: ComputeJob | None = None
        self._destination: Path | None = None
        self._timer = QTimer(self)
        self._timer.setInterval(200)
        self._timer.timeout.connect(self._poll)
        self._counters = dict.fromkeys(SUPPORT_KINDS + LOAD_KINDS, 0)
        self._next_uid = 1

        layout = QVBoxLayout(self)
        layout.setContentsMargins(8, 8, 8, 8)
        layout.setSpacing(8)
        self.search = ParameterSearch(self.parameter_rows)
        layout.addWidget(self.search)

        # Material, as the slicers' filament box.
        self.material_box = SettingsBox("material")
        self.material = QComboBox()
        self.material.currentIndexChanged.connect(self._material_changed)
        self.material_row = self.material_box.add_row(
            ParameterRow("material", self.material, "pla")
        )
        self.material_info = QLabel()
        self.material_info.setObjectName("muted")
        self.material_info.setWordWrap(True)
        self.material_box.add_widget(self.material_info)
        layout.addWidget(self.material_box)

        # The study: supports and loads, in a tree.
        self.study_box = SettingsBox("study")
        self.selection_label = QLabel()
        self.selection_label.setObjectName("muted")
        self.selection_label.setWordWrap(True)
        self.study_box.add_widget(self.selection_label)
        self.tree = QTreeWidget()
        self.tree.setHeaderHidden(True)
        self.tree.setRootIsDecorated(True)
        self.tree.setMinimumHeight(150)
        self.tree.setContextMenuPolicy(Qt.ContextMenuPolicy.CustomContextMenu)
        self.tree.customContextMenuRequested.connect(self._context_menu)
        self.tree.itemDoubleClicked.connect(self._double_clicked)
        self.tree.currentItemChanged.connect(self._current_changed)
        self.material_node = QTreeWidgetItem(self.tree)
        self.supports_node = QTreeWidgetItem(self.tree)
        self.loads_node = QTreeWidgetItem(self.tree)
        for node in (self.supports_node, self.loads_node):
            node.setExpanded(True)
        self.study_box.add_widget(self.tree, 1)
        self.check_label = QLabel()
        self.check_label.setWordWrap(True)
        self.check_label.setObjectName("check")
        self.study_box.add_widget(self.check_label)
        layout.addWidget(self.study_box, 1)

        # The mesh and the solver, with an Advanced switch as the slicers' process box.
        self.mesh_box = SettingsBox("mesh", advanced_switch=True)
        self.element_size = self._spin(0.2, 50)
        self.element_size.setValue(2.0)
        self.element_size.setSuffix(" mm")
        self.size_row = self.mesh_box.add_row(ParameterRow("size", self.element_size, 2.0))
        self.order = QComboBox()
        self.order.addItem("", 2)
        self.order.addItem("", 1)
        self.order_row = self.mesh_box.add_row(ParameterRow("order", self.order, 2, advanced=True))
        self.critical_count = QSpinBox()
        self.critical_count.setRange(1, 50)
        self.critical_count.setValue(5)
        self.critical_row = self.mesh_box.add_row(
            ParameterRow("critical", self.critical_count, 5, advanced=True)
        )
        layout.addWidget(self.mesh_box)

        buttons = QHBoxLayout()
        self.run_button = QPushButton()  # shown in the window's top bar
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
        self._load_materials()
        self.retranslate()
        self._update()

    def parameter_rows(self) -> list[tuple[SettingsBox, ParameterRow]]:
        """Every parameter of the panel, for the search and the speed dial."""
        return [(b, r) for b in (self.material_box, self.mesh_box) for r in b.rows]

    @staticmethod
    def _spin(low: float, high: float) -> QDoubleSpinBox:
        spin = QDoubleSpinBox()
        spin.setRange(low, high)
        spin.setDecimals(3)
        spin.setMinimumWidth(60)
        return spin

    def _load_materials(self) -> None:
        from fea3d.core.materials.library import load_library

        self.materials = {m.id: m for m in load_library()}
        for material in self.materials.values():
            self.material.addItem(material.name, material.id)

    # ----- texts -----

    def kind_names(self) -> dict[str, str]:
        return {
            "fixed": self.tr("Fixed support"),
            "sliding": self.tr("Sliding support"),
            "force": self.tr("Force"),
            "pressure": self.tr("Pressure"),
        }

    def retranslate(self) -> None:
        muted = self.palette().placeholderText().color().name()
        self.material_box.set_title(self.tr("Material"), muted)
        self.study_box.set_title(self.tr("Study"), KIND_COLOURS["fixed"])
        self.mesh_box.set_title(self.tr("Mesh and solver"), muted)
        self.mesh_box.advanced.setText(self.tr("Advanced"))
        self.mesh_box.advanced.setToolTip(self.tr("Show every parameter"))
        self.search.setPlaceholderText(self.tr("Search parameter (⌘F)"))
        self.material_row.set_text(
            self.tr("Material"), self.tr("The plastic of the part, from the material library.")
        )
        self.size_row.set_text(
            self.tr("Element size"),
            self.tr("Edge length of the tetrahedra: smaller is more accurate and slower."),
        )
        self.order_row.set_text(
            self.tr("Element order"),
            self.tr("Quadratic elements bend correctly; linear ones are stiffer but quicker."),
        )
        self.order.setItemText(0, self.tr("Quadratic"))
        self.order.setItemText(1, self.tr("Linear"))
        self.critical_row.set_text(
            self.tr("Critical points"), self.tr("How many weakest points the results list.")
        )
        for row in (self.material_row, self.size_row, self.order_row, self.critical_row):
            row.reset_button.setToolTip(self.tr("Back to the default value"))
        self.search.refresh()
        self._material_changed()
        self.run_button.setText(self.tr("Calculate"))
        self.compare_button.setText(self.tr("Compare 6 orientations"))
        self.cancel_button.setText(self.tr("Cancel"))
        self.set_preferences(self.preferences)
        self._update()

    def changeEvent(self, event) -> None:
        if event.type() == QEvent.Type.LanguageChange:
            self.retranslate()
        super().changeEvent(event)

    def set_preferences(self, preferences: Preferences) -> None:
        self.preferences = preferences
        self._fill_tree()
        if hasattr(self, "material_info"):
            self._material_changed()

    def _material_changed(self, *_) -> None:
        """The tree shows the material; the box shows its main constants."""
        self._fill_tree()
        material = getattr(self, "materials", {}).get(self.material.currentData())
        if material is None:
            self.material_info.setText("")
            return
        p = self.preferences
        text = self.tr("E along the bead {0} · across layers {1} · strength in Z {2}").format(
            p.format(material.elasticity.E1, "stress", 4),
            p.format(material.elasticity.E3, "stress", 4),
            p.format(material.strength.Zt, "stress", 3),
        )
        if not material.calibrated:
            text += "\n" + self.tr("Not calibrated: indicative values.")
        self.material_info.setText(text)

    # ----- the object and the picked faces -----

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

    def faces_normal(self, triangles: np.ndarray) -> np.ndarray:
        """Area-weighted mean outward normal of ``triangles`` (unit; zero if none)."""
        if self.surface is None or len(triangles) == 0:
            return np.zeros(3)
        normals = np.asarray(self.surface.face_normals)[triangles]
        areas = np.asarray(self.surface.area_faces)[triangles]
        mean = (normals * areas[:, None]).sum(axis=0)
        length = np.linalg.norm(mean)
        return mean / length if length > 0 else np.zeros(3)

    # ----- items -----

    def add_item(
        self,
        kind: str,
        value=None,
        axes: tuple[bool, bool, bool] = (True, True, True),
        direction: str = "vector",
        triangles: np.ndarray | None = None,
    ) -> LoadItem | None:
        """A support or load on ``triangles`` (default: the picked faces).

        ``value`` is in display units: the force (x, y, z), or its magnitude when
        ``direction`` is "normal" (positive pushes into the faces); the pressure.
        """
        triangles = self.selection if triangles is None else np.asarray(triangles, np.int64)
        if triangles.size == 0:
            return None
        self._counters[kind] += 1
        item = LoadItem(
            kind,
            f"{self.kind_names()[kind]} {self._counters[kind]}",
            triangles.copy(),
            uid=self._next_uid,
        )
        self._next_uid += 1
        self._set_values(item, value, axes, direction)
        self.items.append(item)
        self._changed()
        return item

    def update_item(
        self,
        item: LoadItem,
        value=None,
        axes: tuple[bool, bool, bool] = (True, True, True),
        direction: str = "vector",
        triangles: np.ndarray | None = None,
    ) -> None:
        if triangles is not None and len(triangles):
            item.triangles = np.asarray(triangles, np.int64).copy()
        self._set_values(item, value, axes, direction)
        self._changed()

    def _set_values(self, item: LoadItem, value, axes, direction) -> None:
        item.axes = tuple(bool(a) for a in axes) if item.kind == "fixed" else (True, True, True)
        item.direction = direction if item.kind == "force" else "vector"
        if item.kind == "force":
            if direction == "normal":
                magnitude = self.preferences.from_display(float(value or 0.0), "force")
                item.magnitude = magnitude
                item.value = tuple(-magnitude * self.faces_normal(item.triangles))
            else:
                vector = value if value is not None else (0.0, 0.0, 0.0)
                item.value = tuple(self.preferences.from_display(v, "force") for v in vector)
        elif item.kind == "pressure":
            item.value = self.preferences.from_display(float(value or 0.0), "stress")
        else:
            item.value = None

    def remove_item(self, item: LoadItem) -> None:
        if item in self.items:
            self.items.remove(item)
            self._changed()

    def set_suppressed(self, item: LoadItem, suppressed: bool) -> None:
        item.suppressed = suppressed
        self._changed()

    def active_items(self) -> list[LoadItem]:
        return [i for i in self.items if not i.suppressed]

    def _changed(self) -> None:
        self._update()
        self.items_changed.emit()

    def load_case(self) -> LoadCase:
        active = self.active_items()
        supports = [i.schema() for i in active if i.is_support]
        loads = [i.schema() for i in active if not i.is_support]
        return LoadCase(name="load case 1", supports=tuple(supports), loads=tuple(loads))

    def describe(self, item: LoadItem) -> str:
        """The value of an item, as text in the display units."""
        if item.kind == "force":
            if item.direction == "normal":
                return self.tr("{0} normal").format(
                    self.preferences.format(item.magnitude, "force", 3)
                )
            values = ", ".join(self.preferences.format(v, "force", 3) for v in item.value)
            return f"({values})"
        if item.kind == "pressure":
            return self.preferences.format(item.value, "stress", 3)
        if item.kind == "fixed" and not all(item.axes):
            return " ".join(f"U{a}" for a, held in zip("xyz", item.axes, strict=True) if held)
        return ""

    # ----- tree -----

    def _fill_tree(self) -> None:
        if not hasattr(self, "tree"):
            return
        current = self.current_item()
        self.material_node.setText(0, self.tr("Material: {0}").format(self.material.currentText()))
        self.supports_node.setText(0, self.tr("Supports"))
        self.loads_node.setText(0, self.tr("Loads"))
        muted = self.palette().placeholderText().color().name()
        self.material_node.setIcon(0, icon("iso", muted, size=16))
        self.supports_node.setIcon(0, icon("anchor", KIND_COLOURS["fixed"], size=16))
        self.loads_node.setIcon(0, icon("arrow", KIND_COLOURS["force"], size=16))
        for node in (self.supports_node, self.loads_node):
            node.takeChildren()
        for item in self.items:
            node = self.supports_node if item.is_support else self.loads_node
            row = QTreeWidgetItem(node)
            text = item.name
            if detail := self.describe(item):
                text += f"  ·  {detail}"
            if item.suppressed:
                text += "  " + self.tr("(suppressed)")
            row.setText(0, text)
            colour = "#9a9a9a" if item.suppressed else KIND_COLOURS[item.kind]
            row.setIcon(0, icon(KIND_ICONS[item.kind], colour, size=16))
            row.setToolTip(0, self.tr("{0} triangles").format(len(item.triangles)))
            row.setData(0, _ITEM_ROLE, item.uid)
            if item.suppressed:
                row.setForeground(0, self.palette().placeholderText())
            if item is current:
                self.tree.setCurrentItem(row)
        for node in (self.supports_node, self.loads_node):
            node.setExpanded(True)

    def item_by_uid(self, uid) -> LoadItem | None:
        return next((i for i in self.items if i.uid == uid), None)

    def current_item(self) -> LoadItem | None:
        row = self.tree.currentItem() if hasattr(self, "tree") else None
        return None if row is None else self.item_by_uid(row.data(0, _ITEM_ROLE))

    def _double_clicked(self, row: QTreeWidgetItem, _column: int) -> None:
        item = self.item_by_uid(row.data(0, _ITEM_ROLE))
        if item is not None:
            self.edit_requested.emit(item)

    def _current_changed(self, *_) -> None:
        self.highlighted.emit(self.current_item())

    def _context_menu(self, position) -> None:
        row = self.tree.itemAt(position)
        item = None if row is None else self.item_by_uid(row.data(0, _ITEM_ROLE))
        if item is None:
            return
        menu = QMenu(self)
        menu.addAction(self.tr("Edit…"), lambda: self.edit_requested.emit(item))
        label = self.tr("Unsuppress") if item.suppressed else self.tr("Suppress")
        menu.addAction(label, lambda: self.set_suppressed(item, not item.suppressed))
        menu.addSeparator()
        menu.addAction(self.tr("Delete"), lambda: self.remove_item(item))
        menu.exec(self.tree.viewport().mapToGlobal(position))

    # ----- state -----

    def problems(self) -> list[str]:
        """What is missing before the analysis can run."""
        return [text for _, text in self.issues()]

    def issues(self) -> list[tuple[str, str]]:
        """(what, text) of each problem: "object", "support", "load" or "zero:<uid>"."""
        active = self.active_items()
        found = []
        if self.object_id is None:
            found.append(("object", self.tr("Open a project and choose a part.")))
            return found
        if not any(i.is_support for i in active):
            found.append(("support", self.tr("Add a support: Supports in the top bar.")))
        if not any(not i.is_support for i in active):
            found.append(("load", self.tr("Add a load: Loads in the top bar.")))
        for item in active:
            zero = (item.kind == "force" and not np.any(item.value)) or (
                item.kind == "pressure" and not item.value
            )
            if zero:
                found.append((f"zero:{item.uid}", self.tr("{0} is zero.").format(item.name)))
        return found

    def _update(self) -> None:
        if self.selection.size:
            area = self.preferences.format(self.selection_area, "length", 4).split()[0]
            unit = self.preferences.units["length"]
            self.selection_label.setText(
                self.tr("Selected: {0} triangles, {1} {2}²").format(self.selection.size, area, unit)
            )
        else:
            self.selection_label.setText(self.tr("Click faces of the part to select them."))
        self._fill_tree()
        problems = self.problems()
        self.check_label.setText(problems[0] if problems else self.tr("Ready to calculate."))
        self.check_label.setProperty("ok", not problems)
        self.check_label.style().unpolish(self.check_label)
        self.check_label.style().polish(self.check_label)
        running = self.job is not None and self.job.state is JobState.RUNNING
        ready = not problems
        self.run_button.setEnabled(ready and not running)
        self.compare_button.setEnabled(ready and not running)
        self.cancel_button.setEnabled(running)

    # ----- running -----

    def request(self) -> AnalysisRequest:
        return AnalysisRequest(
            project_3mf=str(self.project),
            object=str(self.object_id),
            material=self.material.currentData(),
            load_case=self.load_case(),
            edge_length=self.element_size.value(),
            order=self.order.currentData(),
            critical_points=self.critical_count.value(),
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
                self.failed.emit(str(event.data["message"]))
            elif event.kind == "cancelled":
                self._timer.stop()
                self.progress.setValue(0)
                self.status.setText(self.tr("Cancelled."))
        self._update()

    def marks(self, n_triangles: int, highlight: LoadItem | None = None) -> np.ndarray:
        """Per triangle: 0 part, 1 selected (or the item picked in the tree), 2 support, 3 load."""
        marks = np.zeros(n_triangles)
        for item in self.active_items():
            marks[item.triangles] = 2 if item.is_support else 3
        if highlight is not None:
            marks[highlight.triangles] = 1
        marks[self.selection] = 1
        return marks
