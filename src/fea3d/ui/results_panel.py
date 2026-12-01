"""Result maps, cuts, thresholds, probes and critical points (pedido 19).

A finished analysis writes ``fields.vtu`` (every field per element or node) and
``results.yaml`` (the summary). This panel shows them in the 3D view:

- **map** of the safety factor (low is red), displacement, von Mises, sigma33, tau13 or
  tau23 (the stresses that open layers), optionally on the deformed shape;
- **cut** by a plane across X, Y or Z, at a chosen position, to see inside;
- **threshold**: only the elements below a safety factor, or above a stress;
- **probe**: a click on an element shows its values;
- the list of **critical points**: a click marks the point in the view;
- with several **load cases** (pedido 26), which one to show (it opens on the worst).
"""

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pyvista as pv
import yaml
from PySide6.QtCore import QEvent, Qt, Signal
from PySide6.QtWidgets import (
    QCheckBox,
    QComboBox,
    QDoubleSpinBox,
    QFormLayout,
    QGroupBox,
    QHBoxLayout,
    QLabel,
    QListWidget,
    QPushButton,
    QSlider,
    QVBoxLayout,
    QWidget,
)

from fea3d.ui.preferences import Preferences

#: Field name in fields.vtu -> (kind for units, on points, lower is worse).
FIELDS = {
    "safety_factor": (None, False, True),
    "displacement_magnitude": ("length", True, False),
    "von_mises": ("stress", False, False),
    "s33": ("stress", False, False),
    "t13": ("stress", False, False),
    "t23": ("stress", False, False),
}
#: The safety factor colour scale stops here: everything above is "safe".
SAFETY_SCALE_MAX = 5.0


def clear_critical(plotter) -> None:
    """Remove the marker of a critical point and its number (pyvista names the number
    ``critical_label-labels``)."""
    for name in [n for n in plotter.actors if n == "critical" or n.startswith("critical_label")]:
        plotter.remove_actor(name)


def clear_scalar_bars(plotter) -> None:
    """Remove every colour bar (pyvista fails when asked to remove one that is not there)."""
    for title in list(plotter.scalar_bars.keys()):
        plotter.remove_scalar_bar(title)


@dataclass
class Probe:
    cell: int
    position: np.ndarray
    values: dict[str, float]


class ResultsPanel(QWidget):
    #: Asks the window to show the model (the load case) again.
    back_to_model = Signal()

    def __init__(self, plotter=None, parent=None):
        super().__init__(parent)
        self.plotter = plotter
        self.preferences = Preferences()
        self.grid: pv.UnstructuredGrid | None = None
        self.summary: dict = {}
        self.folder: Path | None = None
        self.shown: pv.DataSet | None = None
        self.probe: Probe | None = None

        self.root: Path | None = None
        self.cases: list[dict] = []
        layout = QVBoxLayout(self)
        case_row = QHBoxLayout()
        self.case_label = QLabel()
        self.case = QComboBox()
        self.case.currentIndexChanged.connect(self._case_changed)
        case_row.addWidget(self.case_label)
        case_row.addWidget(self.case, 1)
        self.case_row = QWidget()
        self.case_row.setLayout(case_row)
        self.case_row.hide()
        layout.addWidget(self.case_row)
        self.summary_label = QLabel()
        self.summary_label.setWordWrap(True)
        layout.addWidget(self.summary_label)

        form = QFormLayout()
        self.field = QComboBox()
        self.field.currentIndexChanged.connect(self.update_view)
        self.field_label = QLabel()
        form.addRow(self.field_label, self.field)
        self.deformed = QCheckBox()
        self.deformed.toggled.connect(self.update_view)
        self.scale = QDoubleSpinBox()
        self.scale.setRange(0, 1e6)
        self.scale.setValue(100)
        self.scale.valueChanged.connect(self.update_view)
        row = QHBoxLayout()
        row.addWidget(self.deformed)
        row.addWidget(self.scale)
        self.deformed_label = QLabel()
        form.addRow(self.deformed_label, row)
        layout.addLayout(form)

        self.cut_box = QGroupBox()
        self.cut_box.setCheckable(True)
        self.cut_box.setChecked(False)
        self.cut_box.toggled.connect(self.update_view)
        cut = QHBoxLayout(self.cut_box)
        self.cut_axis = QComboBox()
        self.cut_axis.addItems(["X", "Y", "Z"])
        self.cut_axis.currentIndexChanged.connect(self.update_view)
        self.cut_position = QSlider(Qt.Orientation.Horizontal)
        self.cut_position.setRange(0, 100)
        self.cut_position.setValue(50)
        self.cut_position.valueChanged.connect(self.update_view)
        cut.addWidget(self.cut_axis)
        cut.addWidget(self.cut_position)
        layout.addWidget(self.cut_box)

        self.threshold_box = QGroupBox()
        self.threshold_box.setCheckable(True)
        self.threshold_box.setChecked(False)
        self.threshold_box.toggled.connect(self.update_view)
        threshold = QHBoxLayout(self.threshold_box)
        self.threshold = QDoubleSpinBox()
        self.threshold.setRange(-1e9, 1e9)
        self.threshold.setDecimals(3)
        self.threshold.setValue(2.0)
        self.threshold.valueChanged.connect(self.update_view)
        self.threshold_label = QLabel()
        threshold.addWidget(self.threshold_label)
        threshold.addWidget(self.threshold)
        layout.addWidget(self.threshold_box)

        self.critical_label = QLabel()
        layout.addWidget(self.critical_label)
        self.critical = QListWidget()
        self.critical.currentRowChanged.connect(self.show_critical)
        layout.addWidget(self.critical)
        self.probe_label = QLabel()
        self.probe_label.setWordWrap(True)
        self.probe_label.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
        layout.addWidget(self.probe_label)
        self.back_button = QPushButton()
        self.back_button.clicked.connect(self.back_to_model.emit)
        layout.addWidget(self.back_button)
        layout.addStretch()
        self.retranslate()

    # ----- texts -----

    def field_names(self) -> dict[str, str]:
        return {
            "safety_factor": self.tr("Safety factor (Tsai-Wu)"),
            "displacement_magnitude": self.tr("Displacement"),
            "von_mises": self.tr("Von Mises stress"),
            "s33": self.tr("σ33 (between layers)"),
            "t13": self.tr("τ13 (between layers)"),
            "t23": self.tr("τ23 (between layers)"),
        }

    def retranslate(self) -> None:
        current = self.field.currentData()
        self.field.blockSignals(True)
        self.field.clear()
        for key, name in self.field_names().items():
            self.field.addItem(name, key)
        self.field.setCurrentIndex(max(0, self.field.findData(current)))
        self.field.blockSignals(False)
        self.field_label.setText(self.tr("Map"))
        self.case_label.setText(self.tr("Load case"))
        self.deformed_label.setText(self.tr("Deformed, ×"))
        self.cut_box.setTitle(self.tr("Cut"))
        self.threshold_box.setTitle(self.tr("Threshold"))
        self.critical_label.setText(self.tr("Critical points"))
        self.back_button.setText(self.tr("Back to the load case"))
        self._update_threshold_label()
        self._update_summary()
        self._update_probe()

    def changeEvent(self, event) -> None:
        if event.type() == QEvent.Type.LanguageChange:
            self.retranslate()
        super().changeEvent(event)

    def set_preferences(self, preferences: Preferences) -> None:
        self.preferences = preferences
        self._update_summary()
        self._update_probe()
        self._fill_critical()

    # ----- loading -----

    def load(self, folder: str | Path) -> None:
        """The results in ``folder``; with several load cases, the governing one first."""
        self.root = Path(folder)
        summary = yaml.safe_load((self.root / "results.yaml").read_text("utf-8")) or {}
        self.cases = list(summary.get("cases", []))
        self.case.blockSignals(True)
        self.case.clear()
        governing = 0
        for k, case in enumerate(self.cases):
            sf = case.get("safety_factor")
            text = case["name"] if sf is None else f"{case['name']}  ·  SF {self._number(sf, 2)}"
            self.case.addItem(text)
            if case["name"] == summary.get("load_case"):
                governing = k
        self.case.setCurrentIndex(governing)
        self.case.blockSignals(False)
        self.case_row.setVisible(len(self.cases) > 1)
        self._show_folder(self.root)

    def _case_changed(self, index: int) -> None:
        if self.root is not None and 0 <= index < len(self.cases):
            self._show_folder(self.root / self.cases[index]["folder"])

    def _show_folder(self, folder: Path) -> None:
        self.folder = Path(folder)
        self.summary = yaml.safe_load((self.folder / "results.yaml").read_text("utf-8")) or {}
        grid = pv.read(self.folder / self.summary.get("fields_file", "fields.vtu"))
        grid.cell_data["cell_id"] = np.arange(grid.n_cells)
        self.grid = grid
        self.probe = None
        self._fill_critical()
        self.retranslate()
        self.update_view()

    def _fill_critical(self) -> None:
        self.critical.blockSignals(True)
        self.critical.clear()
        regions = {
            "walls": self.tr("wall"),
            "top_bottom": self.tr("top/bottom"),
            "infill": self.tr("infill"),
        }
        modes = self.mode_names()
        for k, point in enumerate(self.summary.get("critical_points", []), start=1):
            sf = self._number(point["safety_factor"], 2)
            region = regions.get(point["region"], point["region"])
            mode = modes.get(point["mode"], point["mode"])
            self.critical.addItem(f"{k}.  {sf}  ·  {region}, {mode}")
        self.critical.blockSignals(False)

    def mode_names(self) -> dict[str, str]:
        """How a point fails (the names the failure criterion writes), in words."""
        return {
            "along the bead": self.tr("along the bead"),
            "across the bead": self.tr("across the bead"),
            "between layers (Z)": self.tr("layers pulling apart"),
            "shear 2-3 (between layers)": self.tr("layers sliding across the bead"),
            "shear 1-3 (between layers)": self.tr("layers sliding along the bead"),
            "shear in the layer": self.tr("shear in the layer"),
        }

    def _number(self, value: float, digits: int) -> str:
        return f"{value:.{digits}f}".replace(".", self.preferences.decimal_point())

    def _update_summary(self) -> None:
        sf = self.summary.get("safety_factor")
        if not self.summary:
            self.summary_label.setText(self.tr("No results yet."))
            return
        lines = []
        if sf:
            lines.append(
                self.tr("Safety factor: {0} (from {1} to {2})").format(
                    self._number(sf["nominal"], 2),
                    self._number(sf["low"], 2),
                    self._number(sf["high"], 2),
                )
            )
        lines.append(
            self.tr("Largest displacement: {0}").format(
                self.preferences.format(self.summary["max_displacement_mm"], "length", 3)
            )
        )
        lines.append(
            self.tr("Largest von Mises stress: {0}").format(
                self.preferences.format(self.summary["max_von_mises_mpa"], "stress", 3)
            )
        )
        lines.extend(self.summary.get("notes", []))
        self.summary_label.setText("\n".join(lines))

    def _update_threshold_label(self) -> None:
        key = self.field.currentData() or "safety_factor"
        lower_is_worse = FIELDS[key][2]
        self.threshold_label.setText(
            self.tr("Show below") if lower_is_worse else self.tr("Show above")
        )

    # ----- view -----

    def dataset(self) -> pv.DataSet | None:
        """What the view shows: the grid, deformed, cut and thresholded as set."""
        if self.grid is None:
            return None
        key = self.field.currentData() or "safety_factor"
        data = self.grid
        if self.deformed.isChecked() and "displacement" in data.point_data:
            data = data.copy()
            data.points = data.points + self.scale.value() * data.point_data["displacement"]
        if self.threshold_box.isChecked():
            lower_is_worse = FIELDS[key][2]
            if FIELDS[key][1]:  # nodal field: the mean over each element
                values = data.point_data_to_cell_data().cell_data[key]
            else:
                values = data.cell_data[key]
            value = self._from_display(self.threshold.value(), key)
            keep = np.flatnonzero(values < value if lower_is_worse else values > value)
            data = data.extract_cells(keep)
        if self.cut_box.isChecked() and data.n_cells:
            axis = self.cut_axis.currentIndex()
            low, high = data.bounds[2 * axis], data.bounds[2 * axis + 1]
            origin = list(data.center)
            origin[axis] = low + (high - low) * self.cut_position.value() / 100
            normal = [0.0, 0.0, 0.0]
            normal[axis] = 1.0
            data = data.clip(normal=normal, origin=origin, crinkle=True)
        return data

    def _from_display(self, value: float, key: str) -> float:
        kind = FIELDS[key][0]
        return value if kind is None else self.preferences.from_display(value, kind)

    def update_view(self) -> None:
        self._update_threshold_label()
        if self.plotter is None or self.grid is None:
            return
        key = self.field.currentData() or "safety_factor"
        data = self.dataset()
        self.shown = data
        self.plotter.remove_actor("results")
        self.plotter.remove_actor("part")
        clear_critical(self.plotter)
        clear_scalar_bars(self.plotter)
        if data is None or data.n_cells == 0:
            self.plotter.render()
            return
        kind = FIELDS[key][0]
        values = data.point_data[key] if FIELDS[key][1] else data.cell_data[key]
        # Length and stress units are linear: one factor converts them all.
        display = values if kind is None else values * self.preferences.to_display(1.0, kind)
        unit = "" if kind is None else f" ({self.preferences.units[kind]})"
        if FIELDS[key][1]:
            data.point_data["shown"] = display
        else:
            data.cell_data["shown"] = display
        if key == "safety_factor":
            limits, cmap = (0.0, SAFETY_SCALE_MAX), "RdYlGn"
        else:
            limits, cmap = (float(np.min(display)), float(np.max(display))), "turbo"
            if limits[0] == limits[1]:
                limits = (limits[0] - 1, limits[1] + 1)
        self.plotter.add_mesh(
            data,
            scalars="shown",
            cmap=cmap,
            clim=limits,
            name="results",
            show_edges=False,
            scalar_bar_args=self._bar(unit.strip(" ()") or " "),
            ambient=0.25,
            diffuse=0.8,
            specular=0.1,
        )
        self.plotter.render()

    def _bar(self, title: str) -> dict:
        """A slim colour bar at the bottom, clear of the axes in the corner. Its name is
        in the legend ("Colour shows"), so the bar keeps only the numbers and the unit."""
        return {
            "title": title,
            "vertical": False,
            "position_x": 0.3,
            "position_y": 0.04,
            "width": 0.4,
            "height": 0.06,
            "n_labels": 5,
            "fmt": "%.3g",
            "title_font_size": 13,
            "label_font_size": 11,
            "font_family": "arial",
            # Over the print plate, which is dark in both themes.
            "color": "#e8eaea",
            "bold": False,
            "shadow": False,
        }

    def show_critical(self, row: int) -> None:
        points = self.summary.get("critical_points", [])
        if self.plotter is None or not 0 <= row < len(points):
            return
        position = np.array(points[row]["position_mm"])
        size = 0.02 * (self.grid.length if self.grid is not None else 10)
        self.plotter.add_mesh(
            pv.Sphere(radius=size, center=position), color="magenta", name="critical"
        )
        # The point is often inside the part (an element's centre): its number shows
        # through, so the click always finds it.
        self.plotter.add_point_labels(
            position[None, :],
            [str(row + 1)],
            name="critical_label",
            font_size=16,
            text_color="white",
            shape="rounded_rect",
            shape_color="magenta",
            shape_opacity=0.9,
            show_points=False,
            always_visible=True,
            pickable=False,
            reset_camera=False,
        )
        if self.grid is not None:
            cell = int(self.grid.find_closest_cell(position))
            self.set_probe(cell)
        self.plotter.render()

    # ----- probes -----

    def probe_picked(self, dataset: pv.DataSet | None, cell: int) -> None:
        """A click on the shown results: map the picked cell to its element."""
        if dataset is None or cell < 0 or "cell_id" not in dataset.cell_data:
            return
        self.set_probe(int(dataset.cell_data["cell_id"][cell]))

    def set_probe(self, cell: int) -> None:
        if self.grid is None:
            return
        values = {}
        for key in FIELDS:
            if FIELDS[key][1]:
                points = self.grid.get_cell(cell).point_ids
                values[key] = float(np.mean(self.grid.point_data[key][points]))
            else:
                values[key] = float(self.grid.cell_data[key][cell])
        for key in ("s11", "s22", "t12"):
            values[key] = float(self.grid.cell_data[key][cell])
        centre = np.asarray(self.grid.extract_cells([cell]).center)
        self.probe = Probe(cell, centre, values)
        self._update_probe()

    def _update_probe(self) -> None:
        p = self.probe
        if p is None:
            self.probe_label.setText(self.tr("Click the part to read the values there."))
            return
        position = ", ".join(self._number(v, 2) for v in p.position)
        stress = ", ".join(
            f"{k} {self.preferences.format(p.values[k], 'stress', 3)}"
            for k in ("s11", "s22", "s33", "t23", "t13", "t12")
        )
        self.probe_label.setText(
            self.tr("Element {0} at ({1}) mm\nSafety factor {2}\nDisplacement {3}\n{4}").format(
                p.cell,
                position,
                self._number(p.values["safety_factor"], 2),
                self.preferences.format(p.values["displacement_magnitude"], "length", 3),
                stress,
            )
        )
