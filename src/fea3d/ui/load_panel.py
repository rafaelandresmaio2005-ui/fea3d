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
    QCheckBox,
    QComboBox,
    QDoubleSpinBox,
    QHBoxLayout,
    QInputDialog,
    QLabel,
    QMenu,
    QProgressBar,
    QPushButton,
    QSpinBox,
    QToolButton,
    QTreeWidget,
    QTreeWidgetItem,
    QVBoxLayout,
    QWidget,
)

from fea3d.compute.executor import ComputeJob, JobState
from fea3d.compute.pipeline import AnalysisRequest
from fea3d.core.schemas.loads import (
    Bolt,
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
LOAD_KINDS = ("force", "pressure", "bolt")
_ITEM_ROLE = Qt.ItemDataRole.UserRole
KIND_ICONS = {
    "fixed": "anchor",
    "sliding": "rollers",
    "force": "arrow",
    "pressure": "pressure",
    "bolt": "bolt",
}
KIND_COLOURS = {
    "fixed": "#2f80ed",
    "sliding": "#2f80ed",
    "force": "#d01b1b",
    "pressure": "#d01b1b",
    "bolt": "#8e44ad",
}


@dataclass
class LoadItem:
    kind: str  # fixed, sliding, force, pressure, bolt
    name: str
    triangles: np.ndarray
    value: tuple[float, float, float] | float | None = None  # internal units
    #: fixed: which of Ux, Uy, Uz are held.
    axes: tuple[bool, bool, bool] = (True, True, True)
    #: force: "normal" (value = magnitude pushing into the faces) or "vector".
    direction: str = "vector"
    magnitude: float = 0.0  # N, for a force normal to the faces
    #: bolt (pedido 26): preload (N), washer diameter (mm, 0 = twice the hole's), and
    #: whether it holds the part (a support) instead of carrying ``value`` as a force.
    preload: float = 0.0
    washer: float = 0.0
    holds: bool = False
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
        if self.kind == "bolt":
            return Bolt(
                name=self.name,
                faces=faces,
                force=tuple(self.value),
                preload=self.preload,
                washer=self.washer,
                holds=self.holds,
            )
        return PressureLoad(name=self.name, faces=faces, pressure=float(self.value))

    @property
    def is_support(self) -> bool:
        return self.kind in SUPPORT_KINDS or (self.kind == "bolt" and self.holds)

    @property
    def is_load(self) -> bool:
        return self.kind in ("force", "pressure") or (self.kind == "bolt" and not self.holds)


@dataclass
class Case:
    """One load case of the study: its name and its supports, loads and bolts."""

    name: str
    items: list[LoadItem] = field(default_factory=list)


class LoadCasePanel(QWidget):
    #: The analysis finished; its results folder.
    finished = Signal(str)
    #: The comparison of orientations finished; its folder.
    compared = Signal(str)
    #: The recommendation of settings finished (pedido 27); its folder.
    recommended = Signal(str)
    #: Items changed (added, edited, suppressed, deleted), for the 3D view.
    items_changed = Signal()
    #: Asks the window to edit an item again (double click or Edit in the tree).
    edit_requested = Signal(object)
    #: The item picked in the tree (None when none), to light up its faces.
    highlighted = Signal(object)
    #: The analysis failed; the message.
    failed = Signal(str)
    #: A job runs (or stopped): running, percent done, stage; for the window's top bar.
    job_state = Signal(bool, int, str)

    def __init__(self, parent=None):
        super().__init__(parent)
        self.cases: list[Case] = [Case("")]  # named in retranslate
        self.case_index = 0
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
        #: The window shows the problems as notices (then this panel only says "ready").
        self.notices_elsewhere = False

        layout = QVBoxLayout(self)
        layout.setContentsMargins(10, 10, 10, 10)
        layout.setSpacing(12)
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
        # Service conditions (pedido 37).
        self.temperature = QDoubleSpinBox()
        self.temperature.setRange(-40.0, 200.0)
        self.temperature.setDecimals(0)
        self.temperature.setValue(23.0)
        self.temperature.setSuffix(" °C")
        self.temperature.valueChanged.connect(self._material_changed)
        self.temperature_row = self.material_box.add_row(
            ParameterRow("temperature", self.temperature, 23.0)
        )
        self.humidity = QDoubleSpinBox()
        self.humidity.setRange(0.0, 100.0)
        self.humidity.setDecimals(0)
        self.humidity.setSuffix(" %")
        self.humidity.valueChanged.connect(self._material_changed)
        self.humidity_row = self.material_box.add_row(ParameterRow("humidity", self.humidity, 0.0))
        self.calibrate_button = QPushButton()
        self.calibrate_button.setObjectName("link")
        self.calibrate_button.clicked.connect(self.ask_calibration)
        self.new_material_button = QPushButton()
        self.new_material_button.setObjectName("link")
        self.new_material_button.clicked.connect(self.ask_new_material)
        links = QHBoxLayout()
        links.addWidget(self.new_material_button)
        links.addWidget(self.calibrate_button)
        links.addStretch()
        self.material_box.layout_.addLayout(links)
        layout.addWidget(self.material_box)

        # The study: supports and loads, in a tree.
        self.study_box = SettingsBox("study")
        case_row = QHBoxLayout()
        self.case_combo = QComboBox()
        self.case_combo.currentIndexChanged.connect(self.set_case)
        self.add_case_button = QToolButton()
        self.add_case_button.setText("+")
        self.add_case_button.clicked.connect(self.add_case)
        self.case_menu_button = QToolButton()
        self.case_menu_button.setText("⋯")
        self.case_menu_button.setPopupMode(QToolButton.ToolButtonPopupMode.InstantPopup)
        self.case_menu = QMenu(self.case_menu_button)
        self.rename_case_action = self.case_menu.addAction("", self._ask_rename_case)
        self.copy_case_action = self.case_menu.addAction("", lambda: self.add_case(copy=True))
        self.remove_case_action = self.case_menu.addAction("", self.remove_case)
        self.case_menu_button.setMenu(self.case_menu)
        case_row.addWidget(self.case_combo, 1)
        case_row.addWidget(self.add_case_button)
        case_row.addWidget(self.case_menu_button)
        self.study_box.layout_.addLayout(case_row)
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
        # Level: N1 (regions from the settings) or N2 (the sliced G-code in voxels).
        self.level = QComboBox()
        self.level.addItem("N1", "n1")
        self.level.addItem("N2", "n2")
        self.level.currentIndexChanged.connect(self._level_changed)
        self.level_row = self.mesh_box.add_row(ParameterRow("level", self.level, "n1"))
        self.gcode_field = QWidget()
        gcode = QHBoxLayout(self.gcode_field)
        gcode.setContentsMargins(0, 0, 0, 0)
        self.gcode_label = QLabel()
        self.gcode_label.setObjectName("muted")
        self.gcode_button = QPushButton()
        self.gcode_button.clicked.connect(self._ask_gcode)
        gcode.addWidget(self.gcode_label, 1)
        gcode.addWidget(self.gcode_button)
        self.mesh_box.add_widget(self.gcode_field)
        self.gcode: Path | None = None
        self.healing = QCheckBox()
        self.healing_row = self.mesh_box.add_row(
            ParameterRow("healing", self.healing, False, advanced=True)
        )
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
        self._level_changed()

        buttons = QHBoxLayout()
        self.run_button = QPushButton()  # shown in the window's top bar
        self.run_button.clicked.connect(self.run)
        self.cancel_button = QPushButton()
        self.cancel_button.clicked.connect(self.cancel)
        self.compare_button = QPushButton()
        self.compare_button.clicked.connect(self.compare)
        self.recommend_button = QPushButton()  # the window asks for the goal first
        buttons.addWidget(self.run_button)
        buttons.addWidget(self.compare_button)
        buttons.addWidget(self.recommend_button)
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

    # ----- level N2 -----

    def _level_changed(self, *_) -> None:
        n2 = self.level.currentData() == "n2"
        self.gcode_field.setVisible(n2)
        self.healing.setEnabled(n2)
        for row in (self.size_row, self.order_row):
            row.setEnabled(not n2)  # N2's elements are the voxels of the G-code
        if hasattr(self, "run_button"):
            self._update()

    def find_gcode(self) -> Path | None:
        """A sliced file of the project next to it: <name>*.gcode.3mf or <name>*.gcode."""
        if self.project is None:
            return None
        folder, stem = self.project.parent, self.project.stem
        for pattern in (f"{stem}*.gcode.3mf", f"{stem}*.gcode"):
            found = sorted(folder.glob(pattern))
            if found:
                return found[0]
        return None

    def set_gcode(self, path: str | Path | None) -> None:
        self.gcode = None if path is None else Path(path)
        self._show_gcode()
        self._update()

    def _show_gcode(self) -> None:
        if self.gcode is None:
            self.gcode_label.setText(self.tr("No sliced G-code yet"))
        else:
            self.gcode_label.setText(self.gcode.name)
            self.gcode_label.setToolTip(str(self.gcode))

    def _ask_gcode(self) -> None:
        from PySide6.QtWidgets import QFileDialog

        start = str(self.project.parent) if self.project else ""
        path, _ = QFileDialog.getOpenFileName(
            self, self.tr("Sliced G-code"), start, self.tr("G-code (*.gcode *.gcode.3mf)")
        )
        if path:
            self.set_gcode(path)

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

    def material_name(self, material) -> str:
        """The material's short name (its uncalibrated note shows under the list)."""
        return material.name.split(" (")[0]

    def material_files(self) -> tuple[str, ...]:
        """The user's library (calibrated materials, pedido 36), when there is one."""
        from fea3d.core.materials.calibration import user_library_path

        path = user_library_path()
        return (str(path),) if path.exists() else ()

    def _load_materials(self, select: str | None = None) -> None:
        from fea3d.core.materials.library import MaterialError, load_library

        try:
            library = load_library(*self.material_files())
        except MaterialError:  # a broken user file must not hide the default library
            library = load_library()
        self.materials = {m.id: m for m in library}
        current = select or self.material.currentData()
        self.material.blockSignals(True)
        self.material.clear()
        for material in self.materials.values():
            mark = "" if material.calibration is None else " ✓"
            self.material.addItem(self.material_name(material) + mark, material.id)
        self.material.setCurrentIndex(max(0, self.material.findData(current)))
        self.material.blockSignals(False)

    def ask_new_material(self) -> None:
        from fea3d.ui.material_dialog import MaterialDialog

        dialog = MaterialDialog(self.materials, self)
        dialog.saved.connect(lambda new_id: self._load_materials(new_id))
        dialog.saved.connect(self._material_changed)
        dialog.exec()

    def ask_calibration(self) -> None:
        from fea3d.ui.calibration_dialog import CalibrationDialog

        dialog = CalibrationDialog(self.materials, self)
        dialog.saved.connect(lambda new_id: self._load_materials(new_id))
        dialog.saved.connect(self._material_changed)
        dialog.exec()

    # ----- texts -----

    def kind_names(self) -> dict[str, str]:
        return {
            "fixed": self.tr("Fixed support"),
            "sliding": self.tr("Sliding support"),
            "force": self.tr("Force"),
            "pressure": self.tr("Pressure"),
            "bolt": self.tr("Bolt"),
        }

    def retranslate(self) -> None:
        if self.cases[0].name == "":
            self.cases[0].name = self.default_case_name(1)
        self._fill_cases()
        self.add_case_button.setToolTip(self.tr("New load case"))
        self.case_menu_button.setToolTip(self.tr("Load case"))
        self.rename_case_action.setText(self.tr("Rename…"))
        self.copy_case_action.setText(self.tr("Duplicate"))
        self.remove_case_action.setText(self.tr("Delete"))
        self.case_combo.setToolTip(
            self.tr("Each load case is calculated; the results open on the worst one.")
        )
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
        self.level_row.set_text(
            self.tr("Level"),
            self.tr("N1 rebuilds the regions from the settings; N2 uses the sliced G-code."),
        )
        self.healing_row.set_text(
            self.tr("Layer healing"),
            self.tr("N2: weaken the layer interfaces by how hot they welded (indicative)."),
        )
        self.gcode_button.setText(self.tr("G-code…"))
        self._show_gcode()
        self.temperature_row.set_text(
            self.tr("Temperature"), self.tr("Temperature the part works at.")
        )
        self.humidity_row.set_text(self.tr("Humidity"), self.tr("Relative humidity around it."))
        self.calibrate_button.setText(self.tr("Calibrate from tests…"))
        self.new_material_button.setText(self.tr("New material…"))
        rows = (self.material_row, self.size_row, self.order_row, self.critical_row)
        extra = (self.level_row, self.healing_row, self.temperature_row, self.humidity_row)
        for row in (*rows, *extra):
            row.reset_button.setToolTip(self.tr("Back to the default value"))
        self.search.refresh()
        self._material_changed()
        self.run_button.setText(self.tr("Calculate"))
        self.compare_button.setText(self.tr("Compare 6 orientations"))
        self.recommend_button.setText(self.tr("Recommend settings…"))
        self.recommend_button.setToolTip(
            self.tr("The walls, infill and layers with the least plastic that reach a goal")
        )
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
        if hasattr(self, "temperature"):
            from fea3d.core.materials.calibration import service_factors

            stiff, strong = service_factors(
                material, self.temperature.value(), self.humidity.value()
            )
            if (stiff, strong) != (1.0, 1.0):
                text += "\n" + self.tr(
                    "In service: stiffness ×{0:.2f}, strength ×{1:.2f} (provisional)."
                ).format(stiff, strong)
        self.material_info.setText(text)

    # ----- the object and the picked faces -----

    def set_object(self, project: str | Path | None, object_id: int | None) -> None:
        self.project = None if project is None else Path(project)
        self.object_id = object_id
        self.cases = [Case(self.default_case_name(1))]
        self.case_index = 0
        self._counters = dict.fromkeys(self._counters, 0)
        self._fill_cases()
        if hasattr(self, "gcode_label"):
            self.gcode = self.find_gcode()
            self._show_gcode()
        self.set_selection(np.zeros(0, dtype=np.int64), 0.0)

    # ----- load cases (pedido 26) -----

    @property
    def items(self) -> list[LoadItem]:
        """The supports, loads and bolts of the load case shown."""
        return self.cases[self.case_index].items

    def default_case_name(self, number: int) -> str:
        return self.tr("Load case {0}").format(number)

    def _fill_cases(self) -> None:
        if not hasattr(self, "case_combo"):
            return
        self.case_combo.blockSignals(True)
        self.case_combo.clear()
        for case in self.cases:
            self.case_combo.addItem(case.name)
        self.case_combo.setCurrentIndex(self.case_index)
        self.case_combo.blockSignals(False)
        self.remove_case_action.setEnabled(len(self.cases) > 1)

    def set_case(self, index: int) -> None:
        if 0 <= index < len(self.cases) and index != self.case_index:
            self.case_index = index
            self._fill_cases()
            self._changed()

    def add_case(self, copy: bool = False) -> Case:
        """A new, empty load case (or a copy of the one shown), and show it."""
        number = len(self.cases) + 1
        names = {c.name for c in self.cases}
        while self.default_case_name(number) in names:
            number += 1
        case = Case(self.default_case_name(number))
        if copy:
            for item in self.items:
                twin = LoadItem(**{**item.__dict__, "triangles": item.triangles.copy()})
                twin.uid = self._next_uid
                self._next_uid += 1
                case.items.append(twin)
        self.cases.append(case)
        self.case_index = len(self.cases) - 1
        self._fill_cases()
        self._changed()
        return case

    def remove_case(self) -> None:
        if len(self.cases) > 1:
            del self.cases[self.case_index]
            self.case_index = min(self.case_index, len(self.cases) - 1)
            self._fill_cases()
            self._changed()

    def rename_case(self, name: str) -> bool:
        name = name.strip()
        others = {c.name for k, c in enumerate(self.cases) if k != self.case_index}
        if not name or name in others:
            return False
        self.cases[self.case_index].name = name
        self._fill_cases()
        return True

    def _ask_rename_case(self) -> None:
        name, ok = QInputDialog.getText(
            self,
            self.tr("Rename load case"),
            self.tr("Name"),
            text=self.cases[self.case_index].name,
        )
        if ok:
            self.rename_case(name)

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

    def hole_of(self, triangles: np.ndarray):
        """The hole whose wall is ``triangles`` (a Hole), or None if they are not one."""
        from fea3d.core.geometry.holes import HoleError, fit_hole

        if self.surface is None or len(triangles) < 3:
            return None
        try:
            return fit_hole(self.surface, triangles)
        except HoleError:
            return None

    # ----- items -----

    def add_item(
        self,
        kind: str,
        value=None,
        axes: tuple[bool, bool, bool] = (True, True, True),
        direction: str = "vector",
        triangles: np.ndarray | None = None,
        **bolt,
    ) -> LoadItem | None:
        """A support, load or bolt on ``triangles`` (default: the picked faces).

        ``value`` is in display units: the force (x, y, z), or its magnitude when
        ``direction`` is "normal" (positive pushes into the faces); the pressure. A bolt
        takes ``preload`` (display force), ``washer`` (display length) and ``holds``.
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
        self._set_values(item, value, axes, direction, **bolt)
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
        **bolt,
    ) -> None:
        if triangles is not None and len(triangles):
            item.triangles = np.asarray(triangles, np.int64).copy()
        self._set_values(item, value, axes, direction, **bolt)
        self._changed()

    def _set_values(
        self, item: LoadItem, value, axes, direction, preload=0.0, washer=0.0, holds=False
    ) -> None:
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
        elif item.kind == "bolt":
            vector = value if value is not None else (0.0, 0.0, 0.0)
            item.value = tuple(self.preferences.from_display(v, "force") for v in vector)
            item.preload = self.preferences.from_display(float(preload), "force")
            item.washer = self.preferences.from_display(float(washer), "length")
            item.holds = bool(holds)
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

    def load_case(self, case: Case | None = None) -> LoadCase:
        """The load case shown (or ``case``) for the compute process."""
        case = self.cases[self.case_index] if case is None else case
        active = [i for i in case.items if not i.suppressed]
        supports = [i.schema() for i in active if i.kind in SUPPORT_KINDS]
        loads = [i.schema() for i in active if i.kind in ("force", "pressure")]
        bolts = [i.schema() for i in active if i.kind == "bolt"]
        return LoadCase(
            name=case.name, supports=tuple(supports), loads=tuple(loads), bolts=tuple(bolts)
        )

    def load_cases(self) -> tuple[LoadCase, ...]:
        return tuple(self.load_case(case) for case in self.cases)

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
        if item.kind == "bolt":
            parts = []
            if item.holds:
                parts.append(self.tr("holds"))
            elif np.any(item.value):
                values = ", ".join(self.preferences.format(v, "force", 3) for v in item.value)
                parts.append(f"({values})")
            if item.preload:
                parts.append(
                    self.tr("preload {0}").format(self.preferences.format(item.preload, "force", 3))
                )
            return "  ".join(parts)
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
        """(what, text) of each problem: "object", "support", "load", "zero:<uid>", or
        "case:<k>" for another load case with a problem."""
        found = []
        if self.object_id is None:
            found.append(("object", self.tr("Open a project and choose a part.")))
            return found
        if self.level.currentData() == "n2" and self.gcode is None:
            found.append(
                ("gcode", self.tr("Choose the sliced G-code for N2: G-code… in the panel."))
            )
        for k, case in enumerate(self.cases):
            active = [i for i in case.items if not i.suppressed]
            problems = []
            if not any(i.is_support for i in active):
                problems.append(("support", self.tr("Add a support: Supports in the top bar.")))
            if not any(i.is_load or (i.kind == "bolt" and i.preload > 0) for i in active):
                problems.append(("load", self.tr("Add a load: Loads in the top bar.")))
            for item in active:
                zero = (item.kind == "force" and not np.any(item.value)) or (
                    item.kind == "pressure" and not item.value
                )
                if zero:
                    problems.append((f"zero:{item.uid}", self.tr("{0} is zero.").format(item.name)))
            if k == self.case_index:
                found = problems + found
            elif problems:
                text = self.tr("{0}: {1}").format(case.name, problems[0][1])
                found.append((f"case:{k}", text))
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
        # In the window the problems are notices over the 3D view: not twice.
        self.check_label.setVisible(not problems or not self.notices_elsewhere)
        self.check_label.style().unpolish(self.check_label)
        self.check_label.style().polish(self.check_label)
        running = self.job is not None and self.job.state is JobState.RUNNING
        ready = not problems
        self.run_button.setEnabled(ready and not running)
        self.compare_button.setEnabled(ready and not running)
        self.recommend_button.setEnabled(ready and not running)
        self.cancel_button.setEnabled(running)
        self.job_state.emit(running, self.progress.value(), self.status.text())

    # ----- running -----

    def request(self) -> AnalysisRequest:
        return AnalysisRequest(
            project_3mf=str(self.project),
            object=str(self.object_id),
            material=self.material.currentData(),
            material_files=self.material_files(),
            service_temperature=self.temperature.value(),
            humidity=self.humidity.value(),
            load_cases=self.load_cases(),
            edge_length=self.element_size.value(),
            order=self.order.currentData(),
            level=self.level.currentData(),
            gcode=None if self.gcode is None else str(self.gcode),
            healing=self.healing.isChecked(),
            critical_points=self.critical_count.value(),
            rve_voxels_per_line=self.rve_voxels_per_line,
        )

    def licensed(self, feature: str) -> bool:
        """Whether the licence allows ``feature`` (pedido 40); says so when it does not."""
        from fea3d import licensing

        if licensing.allowed(feature):
            return True
        self.status.setText(self.tr("Your licence does not include this. Help > Licence."))
        return False

    def run(self) -> bool:
        if self.project is None or self.object_id is None:
            return False
        if not self.licensed(self.level.currentData()):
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

    def recommend(self, goal, samples: int | None = None) -> bool:
        """The settings with the least plastic that reach ``goal`` (pedido 27)."""
        from fea3d.compute.recommend import RecommendationJob

        if self.project is None or self.object_id is None:
            return False
        if not self.licensed("recommend"):
            return False
        root = self.results_root or self.project.parent / f"{self.project.stem} FEA3D"
        self._destination = root / (time.strftime("%Y%m%d-%H%M%S") + "-recommendation")
        self.job = RecommendationJob(self.request(), self._destination, goal, samples)
        self.job.start()
        self.progress.setValue(0)
        self.status.setText(self.tr("Looking for the best settings…"))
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
                if "run" in event.data:
                    kind, number = event.data["run"].split()
                    run = self.tr("sample {0}") if kind == "sample" else self.tr("confirming {0}")
                    text = f"{run.format(number)}: {text}"
                self.status.setText(text)
            elif event.kind == "done" and "recommendation" in event.data:
                self._timer.stop()
                self.progress.setValue(100)
                self.status.setText(self.tr("Settings recommended."))
                self.recommended.emit(str(self._destination))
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
