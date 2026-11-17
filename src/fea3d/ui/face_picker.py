"""Prototype 2: open an STL, pick faces with the mouse, show their area and normal.

Run with ``python -m fea3d.ui.face_picker [part.stl]``.

- Click a face to select it; Shift+click adds or removes faces; Esc clears.
- Dragging still rotates the view: a press and release that move less than a few
  pixels count as a click.
- "Max angle" decides how far a face grows: neighbouring triangles whose normals
  differ by less than it belong to the same face.
"""

import sys
from pathlib import Path

import numpy as np
import pyvista as pv
from PySide6.QtCore import QLocale, Qt
from PySide6.QtGui import QKeySequence, QShortcut
from PySide6.QtWidgets import (
    QApplication,
    QDoubleSpinBox,
    QFileDialog,
    QFormLayout,
    QHBoxLayout,
    QLabel,
    QMainWindow,
    QMessageBox,
    QPushButton,
    QVBoxLayout,
    QWidget,
)
from pyvistaqt import QtInteractor
from vtkmodules.vtkRenderingCore import vtkCellPicker

from fea3d.core.geometry.surface import DEFAULT_MAX_ANGLE_DEG, FaceSelection, SurfaceMesh

CLICK_TOLERANCE_PX = 4
BASE_COLOR = "#c8ccd2"
SELECTED_COLOR = "#ff8a00"
NORMAL_COLOR = "#1f6feb"


class FacePickerWindow(QMainWindow):
    def __init__(self) -> None:
        super().__init__()
        self.setWindowTitle(self.tr("FEA3D - face picker (prototype)"))
        self.resize(1200, 800)

        self.surface: SurfaceMesh | None = None
        self.display_mesh: pv.PolyData | None = None
        self.regions: list[np.ndarray] = []  # one array of triangles per clicked face
        self.seeds: list[int] = []
        self.selection: FaceSelection | None = None
        self._press_position: tuple[int, int] | None = None

        self.plotter = QtInteractor(self)
        self.plotter.set_background("#30343a", top="#15171a")
        self.plotter.add_axes()
        self.plotter.iren.add_observer("LeftButtonPressEvent", self._on_press)
        self.plotter.iren.add_observer("LeftButtonReleaseEvent", self._on_release)
        self.picker = vtkCellPicker()
        self.picker.SetTolerance(0.0005)

        central = QWidget()
        layout = QHBoxLayout(central)
        layout.addWidget(self.plotter.interactor, stretch=1)
        layout.addWidget(self._build_panel())
        self.setCentralWidget(central)

        QShortcut(QKeySequence(Qt.Key.Key_Escape), self, self.clear_selection)
        QShortcut(QKeySequence.StandardKey.Open, self, self.choose_file)

    # ----- panel -----

    def _build_panel(self) -> QWidget:
        panel = QWidget()
        # No fixed width and no word wrap: in a form, a wrapped second line gets hidden,
        # so the panel widens to fit the longest value instead.
        panel.setMinimumWidth(320)
        column = QVBoxLayout(panel)

        open_button = QPushButton(self.tr("Open STL..."))
        open_button.clicked.connect(self.choose_file)
        clear_button = QPushButton(self.tr("Clear selection"))
        clear_button.clicked.connect(self.clear_selection)

        self.angle_box = QDoubleSpinBox()
        self.angle_box.setRange(0.1, 90.0)
        self.angle_box.setDecimals(1)
        self.angle_box.setSuffix(" °")
        self.angle_box.setValue(DEFAULT_MAX_ANGLE_DEG)
        self.angle_box.valueChanged.connect(self._regrow)

        self.labels = {
            key: QLabel("-")
            for key in ("file", "mesh", "faces", "area", "normal", "flat", "centroid")
        }
        for label in self.labels.values():
            label.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)

        form = QFormLayout()
        form.addRow(self.tr("File"), self.labels["file"])
        form.addRow(self.tr("Mesh"), self.labels["mesh"])
        form.addRow(self.tr("Max angle"), self.angle_box)
        form.addRow(self.tr("Selected"), self.labels["faces"])
        form.addRow(self.tr("Area"), self.labels["area"])
        form.addRow(self.tr("Normal"), self.labels["normal"])
        form.addRow(self.tr("Flat"), self.labels["flat"])
        form.addRow(self.tr("Centroid"), self.labels["centroid"])

        hint = QLabel(
            self.tr(
                "Click a face to select it.\nShift+click adds or removes faces.\n"
                "Esc clears. Drag to rotate, scroll to zoom.\nUnits: mm."
            )
        )
        hint.setStyleSheet("color: gray")

        column.addWidget(open_button)
        column.addLayout(form)
        column.addWidget(clear_button)
        column.addWidget(hint)
        column.addStretch()
        return panel

    # ----- loading -----

    def choose_file(self) -> None:
        path, _ = QFileDialog.getOpenFileName(
            self, self.tr("Open STL"), str(Path.home()), self.tr("STL files (*.stl)")
        )
        if path:
            self.open_file(path)

    def open_file(self, path: str | Path) -> None:
        try:
            surface = SurfaceMesh.load(path)
        except Exception as error:  # show any reading error to the user
            QMessageBox.critical(self, self.tr("Cannot open file"), f"{Path(path).name}\n{error}")
            return
        self.set_surface(surface, Path(path).name)

    def set_surface(self, surface: SurfaceMesh, name: str) -> None:
        self.surface = surface
        self.display_mesh = pv.PolyData.from_regular_faces(surface.vertices, surface.triangles)
        self.display_mesh.cell_data["selected"] = np.zeros(surface.n_triangles)
        self.regions, self.seeds = [], []

        self.plotter.clear_actors()
        self.plotter.add_mesh(
            self.display_mesh,
            scalars="selected",
            cmap=[BASE_COLOR, SELECTED_COLOR],
            clim=(0, 1),
            show_scalar_bar=False,
            smooth_shading=False,
            name="part",
        )
        self.plotter.reset_camera()

        self.labels["file"].setText(_shorten(name))
        self.labels["file"].setToolTip(name)
        watertight = "" if surface.mesh.is_watertight else self.tr(" - not closed!")
        self.labels["mesh"].setText(
            self.tr("{n} triangles").format(n=QLocale().toString(surface.n_triangles)) + watertight
        )
        self._update_selection()

    # ----- picking -----

    def _on_press(self, *_) -> None:
        self._press_position = self.plotter.iren.get_event_position()

    def _on_release(self, *_) -> None:
        start, self._press_position = self._press_position, None
        if start is None or self.surface is None:
            return
        x, y = self.plotter.iren.get_event_position()
        if abs(x - start[0]) > CLICK_TOLERANCE_PX or abs(y - start[1]) > CLICK_TOLERANCE_PX:
            return  # a drag, not a click
        if not self.picker.Pick(x, y, 0, self.plotter.renderer):
            if not self.plotter.iren.interactor.GetShiftKey():
                self.clear_selection()
            return
        triangle = self.picker.GetCellId()
        if triangle >= 0:
            self.pick_triangle(triangle, add=bool(self.plotter.iren.interactor.GetShiftKey()))

    def pick_triangle(self, triangle: int, add: bool = False) -> None:
        """Select the face containing ``triangle``; with ``add``, toggle it in the selection."""
        assert self.surface is not None
        if add:
            for i, region in enumerate(self.regions):
                if np.isin(triangle, region):
                    del self.regions[i], self.seeds[i]
                    self._update_selection()
                    return
        else:
            self.regions, self.seeds = [], []
        self.seeds.append(triangle)
        self.regions.append(self.surface.grow_face(triangle, self.angle_box.value()))
        self._update_selection()

    def clear_selection(self) -> None:
        self.regions, self.seeds = [], []
        self._update_selection()

    def _regrow(self) -> None:
        if self.surface is not None:
            angle = self.angle_box.value()
            self.regions = [self.surface.grow_face(seed, angle) for seed in self.seeds]
            self._update_selection()

    # ----- display -----

    def _update_selection(self) -> None:
        if self.surface is None or self.display_mesh is None:
            return
        selected = np.concatenate(self.regions) if self.regions else np.array([], dtype=int)
        self.selection = self.surface.describe(selected) if selected.size else None

        flags = self.display_mesh.cell_data["selected"]
        flags[:] = 0
        flags[selected] = 1
        self.display_mesh.Modified()
        self.plotter.remove_actor("normal")

        s = self.selection
        if s is None:
            for key in ("faces", "area", "normal", "flat", "centroid"):
                self.labels[key].setText("-")
        else:
            self.labels["faces"].setText(
                self.tr("{faces} face(s), {triangles} triangles").format(
                    faces=len(self.regions), triangles=QLocale().toString(int(s.triangles.size))
                )
            )
            self.labels["area"].setText(_number(s.area, 3) + " mm²")
            self.labels["centroid"].setText(_vector(s.centroid, 2) + " mm")
            if s.normal is None:
                self.labels["normal"].setText(self.tr("none (normals cancel out)"))
                self.labels["flat"].setText(self.tr("no"))
            else:
                self.labels["normal"].setText(_vector(s.normal, 4, sign=True))
                self.labels["flat"].setText(
                    self.tr("yes")
                    if s.is_flat
                    else self.tr("no (up to {angle}° off)").format(
                        angle=_number(s.max_deviation_deg, 1)
                    )
                )
                length = 0.15 * self.display_mesh.length
                arrow = pv.Arrow(start=s.centroid, direction=s.normal, scale=length)
                self.plotter.add_mesh(arrow, color=NORMAL_COLOR, name="normal", pickable=False)
        self.plotter.render()


def _shorten(text: str, limit: int = 32) -> str:
    """Cut long file names in the middle, so the panel does not grow too wide."""
    if len(text) <= limit:
        return text
    keep = (limit - 1) // 2
    return text[:keep] + "…" + text[-keep:]


def _number(value: float, decimals: int, sign: bool = False) -> str:
    """Number in the system's regional format (decimal comma in Portuguese)."""
    value = round(float(value), decimals) + 0.0  # + 0.0 turns -0.0 into 0.0
    text = QLocale().toString(value, "f", decimals)
    return "+" + text if sign and value >= 0 else text


def _vector(values: np.ndarray, decimals: int, sign: bool = False) -> str:
    separator = "; " if QLocale().decimalPoint() == "," else ", "
    return "(" + separator.join(_number(v, decimals, sign) for v in values) + ")"


def main(argv: list[str] | None = None) -> int:
    argv = sys.argv if argv is None else argv
    app = QApplication.instance() or QApplication(argv)
    window = FacePickerWindow()
    window.show()
    if len(argv) > 1:
        window.open_file(argv[1])
    return app.exec()


if __name__ == "__main__":
    sys.exit(main())
