"""The main window: dockable panels around the 3D view, menus and preferences.

Laid out as the slicers do it: a dark bar of tabs on top (Home, Prepare, Results), the
Home page with the recent projects, and for Prepare and Results the panels (QtAds): the
3D view in the centre, Project and Study on the left, Log at the bottom. They can be
moved, stacked, floated and closed; the arrangement is kept between sessions. Notices
show in the corner of the 3D view, the results get a legend and a height slider over
it, and the menus carry the slicers' shortcuts (0-6 views, Tab, Space, Shift+?). Every
text goes through ``tr`` and changes as soon as the language does.
"""

from dataclasses import replace
from pathlib import Path

import numpy as np
import PySide6QtAds as QtAds
import pyvista as pv
from PySide6.QtCore import QByteArray, QEvent, QObject, QSettings, QSize, Qt, QTimer, Signal
from PySide6.QtGui import QAction, QGuiApplication, QKeySequence
from PySide6.QtWidgets import (
    QAbstractSpinBox,
    QApplication,
    QCheckBox,
    QComboBox,
    QDialog,
    QDialogButtonBox,
    QFileDialog,
    QFormLayout,
    QFrame,
    QHBoxLayout,
    QInputDialog,
    QLabel,
    QLineEdit,
    QMainWindow,
    QMenu,
    QMessageBox,
    QPlainTextEdit,
    QProgressBar,
    QScrollArea,
    QStackedWidget,
    QTabWidget,
    QTextEdit,
    QToolBar,
    QToolButton,
    QTreeWidget,
    QTreeWidgetItem,
    QVBoxLayout,
    QWidget,
)
from pyvistaqt import QtInteractor
from vtkmodules.vtkRenderingCore import vtkCellPicker

from fea3d.core.geometry.surface import SurfaceMesh
from fea3d.ui.conditions import KIND_COLOURS, KIND_ICONS, ConditionDialog
from fea3d.ui.home import HomePage, forget_projects, recent_projects, remember_project
from fea3d.ui.i18n import install_language
from fea3d.ui.icons import icon
from fea3d.ui.load_panel import LoadCasePanel
from fea3d.ui.notifications import NotificationArea
from fea3d.ui.overlays import HeightSlider, ResultsLegend
from fea3d.ui.preferences import (
    DECIMALS,
    LANGUAGES,
    THEMES,
    UNIT_CHOICES,
    Preferences,
    load_preferences,
    save_preferences,
)
from fea3d.ui.results_panel import ResultsPanel, clear_critical, clear_scalar_bars
from fea3d.ui.shortcuts import Command, ShortcutsDialog, SpeedDial, plain, shortcut_text
from fea3d.ui.theme import (
    PLATE,
    PLATE_GRID,
    VIEW_BACKGROUND,
    apply_theme,
    colours,
    dock_style_sheet,
)
from fea3d.ui.tutorial import SETTINGS_KEY, Tutorial

#: Where the panel layout is kept (v2: the fixed sidebar; older layouts are not reused).
LAYOUT_KEY = "layout/v2"
#: Part, selected faces, supports, loads.
MARK_COLOURS = ["#cfd3d4", "#ff6f00", "#2f80ed", "#d01b1b"]
CLICK_TOLERANCE_PX = 4
FACE_ANGLE_DEG = 20.0
#: Alt+click: only the triangles facing within this of the one clicked (a flat wall
#: without the rounded corners that a 20-degree face would run into).
FLAT_ANGLE_DEG = 5.0
#: Side panels never get narrower than this (QtAds lets a dock shrink to 60 px, and a
#: saved layout could keep it there).
SIDEBAR_MIN_WIDTH = 300
RESULTS_MIN_WIDTH = 280
#: How much more than VTK's own fit the part fills the view.
FIT_ZOOM = 1.45
#: Lighting of the part: soft, a little sheen, and a thin outline so its shape reads.
PART_LOOK = {
    "ambient": 0.25,
    "diffuse": 0.8,
    "specular": 0.15,
    "specular_power": 20,
    "silhouette": {"color": "#3a3f41", "line_width": 1.2, "feature_angle": 35},
}
#: Supports and loads drawn on the part.
SYMBOL_COLOURS = {"support": "#2f80ed", "load": "#d01b1b"}
#: Axis colours of the plate (X, Y, Z), as in the slicers.
AXIS_COLOURS = ("#e53935", "#43a047", "#1e88e5")
#: The standard views and their keys, as in the slicers: (camera method, negative).
VIEWS = {
    "iso": ("view_isometric", False),
    "top": ("view_xy", False),
    "bottom": ("view_xy", True),
    "front": ("view_xz", False),
    "rear": ("view_xz", True),
    "left": ("view_yz", True),
    "right": ("view_yz", False),
}
VIEW_KEYS = {name: str(k) for k, name in enumerate(VIEWS)}
#: Keys without modifiers that only act when the focus is not in a text field, and Tab
#: and Space only from the 3D view (elsewhere they move the focus or press buttons).
_TEXT_INPUTS = (QLineEdit, QAbstractSpinBox, QTextEdit, QPlainTextEdit)


class View3D(QWidget):
    """The 3D view of the part, on a print plate with a grid and the X, Y, Z axes, like
    the slicers draw it, under a strip of view buttons. A click (not a drag) on the part
    emits the triangle; the plate cannot be picked."""

    #: (triangle, shift held)
    triangle_clicked = Signal(int, bool)
    #: A click on the background, without Shift.
    background_clicked = Signal()

    def __init__(self, parent=None):
        super().__init__(parent)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(0)
        self.bar = QFrame()
        self.bar.setObjectName("viewbar")
        bar = QHBoxLayout(self.bar)
        bar.setContentsMargins(8, 3, 8, 3)
        bar.setSpacing(2)
        self.buttons: dict[str, QToolButton] = {}
        actions = {
            "iso": self.view_isometric,
            "top": lambda: self.show_view("top"),
            "front": lambda: self.show_view("front"),
            "side": lambda: self.show_view("right"),
            "fit": self.fit,
            "clear": self.background_clicked.emit,
        }
        for name, slot in actions.items():
            if name == "fit":
                bar.addWidget(self._separator())
            button = QToolButton()
            button.setAutoRaise(True)
            button.clicked.connect(slot)
            self.buttons[name] = button
            bar.addWidget(button)
        bar.addStretch()
        self.hint = QLabel()
        bar.addWidget(self.hint)
        layout.addWidget(self.bar)
        self.plotter = QtInteractor(self)
        # The orientation axes in the bottom left corner, in the plate axes' colours.
        x, y, z = AXIS_COLOURS
        self.plotter.add_axes(x_color=x, y_color=y, z_color=z, line_width=3)
        layout.addWidget(self.plotter.interactor)
        self.navigator = None
        self.notifications = NotificationArea(self)
        self.legend = ResultsLegend(self)
        self.height_slider = HeightSlider(self)
        self.theme = "dark"
        self.mesh: pv.PolyData | None = None
        self.picked_dataset: pv.DataSet | None = None
        self.picker = vtkCellPicker()
        self.picker.SetTolerance(0.0005)
        self.picker.PickFromListOff()
        self._press: tuple[int, int] | None = None
        #: Alt (Option on a Mac) was held on the last click on the part.
        self.last_alt = False
        self.plotter.iren.add_observer("LeftButtonPressEvent", self._on_press)
        self.plotter.iren.add_observer("LeftButtonReleaseEvent", self._on_release)
        self.retranslate()

    @staticmethod
    def _separator() -> QFrame:
        line = QFrame()
        line.setObjectName("viewbar_separator")
        line.setFixedSize(1, 18)
        return line

    def retranslate(self) -> None:
        tips = {
            "iso": self.tr("Isometric view"),
            "top": self.tr("Top view"),
            "front": self.tr("Front view"),
            "side": self.tr("Side view"),
            "fit": self.tr("Fit the part in the view"),
            "clear": self.tr("Clear the selection"),
        }
        for name, tip in tips.items():
            self.buttons[name].setToolTip(tip)
        self.hint.setText(
            self.tr(
                "Drag to turn · scroll to zoom · Shift+click adds faces · "
                "Alt+click picks only the flat part"
            )
        )

    def changeEvent(self, event) -> None:
        if event.type() == QEvent.Type.LanguageChange:
            self.retranslate()
        super().changeEvent(event)

    def set_theme(self, theme: str) -> None:
        self.theme = theme
        bottom, top = VIEW_BACKGROUND[theme]
        self.plotter.set_background(bottom, top=top)
        c = colours(theme)
        for name, button in self.buttons.items():
            button.setIcon(icon(name, c["text"], c["disabled"]))
        if self.mesh is not None:
            self.draw_plate()

    # ----- camera -----

    def fit(self) -> None:
        """Zoom to the part (not the whole plate), filling most of the view."""
        if self.mesh is not None:
            self.plotter.reset_camera(bounds=self.mesh.bounds)
            self.plotter.camera.zoom(FIT_ZOOM)
        else:
            self.plotter.reset_camera()
        self.plotter.render()

    def view_isometric(self) -> None:
        self.show_view("iso")

    def show_view(self, name: str) -> None:
        method, negative = VIEWS[name]
        if negative:
            getattr(self.plotter, method)(negative=True, render=False)
        else:
            getattr(self.plotter, method)(render=False)
        self.fit()

    def set_navigator(self, on: bool) -> None:
        """The clickable axes gizmo in the corner, that turns the view to an axis."""
        if on and self.navigator is None:
            try:
                self.navigator = self.plotter.add_camera_orientation_widget()
            except Exception:  # no OpenGL (tests off screen): the view works without it
                self.navigator = None
                return
        if self.navigator is not None:
            self.navigator.SetEnabled(bool(on))
            self.plotter.render()

    def set_orthographic(self, on: bool) -> None:
        if on:
            self.plotter.enable_parallel_projection()
        else:
            self.plotter.disable_parallel_projection()

    # ----- widgets over the view -----

    def resizeEvent(self, event) -> None:
        super().resizeEvent(event)
        self.place_overlays()

    def place_overlays(self) -> None:
        top = self.bar.height() + 12
        self.legend.adjustSize()
        self.legend.move(12, top)
        height = max(160, int((self.height() - top) * 0.6))
        self.height_slider.setFixedHeight(height)
        self.height_slider.move(
            self.width() - self.height_slider.width() - 12,
            top + (self.height() - top - height) // 2,
        )
        for widget in (self.legend, self.height_slider):
            widget.raise_()

    # ----- the part and its plate -----

    def show_surface(self, vertices: np.ndarray, faces: np.ndarray) -> pv.PolyData:
        self.plotter.clear_actors()
        self.mesh = pv.PolyData.from_regular_faces(np.asarray(vertices), np.asarray(faces))
        self.mesh.cell_data["marks"] = np.zeros(self.mesh.n_cells)
        self.plotter.add_mesh(
            self.mesh,
            scalars="marks",
            cmap=MARK_COLOURS,
            clim=(0, len(MARK_COLOURS) - 1),
            show_scalar_bar=False,
            smooth_shading=False,
            name="part",
            **PART_LOOK,
        )
        self.draw_plate()
        self.plotter.view_isometric(render=False)
        self.fit()
        return self.mesh

    def draw_plate(self) -> None:
        """A square plate under the part, with a 10 mm grid and the axes at its corner."""
        x0, x1, y0, y1, z0, _ = self.mesh.bounds
        extent = max(x1 - x0, y1 - y0, 1.0)
        step = 10.0 if extent < 150 else 20.0
        size = step * np.ceil((1.6 * extent + 2 * step) / step)
        cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
        cx, cy = step * round(cx / step), step * round(cy / step)
        lift = 1e-3 * size
        z = z0 - lift
        self.plotter.add_mesh(
            pv.Plane(center=(cx, cy, z - lift), direction=(0, 0, 1), i_size=size, j_size=size),
            color=PLATE[self.theme],
            name="plate",
            pickable=False,
            lighting=False,
            # Seen from below the plate is not drawn: it must not hide the part's
            # bottom, often the face that is held.
            culling="back",
        )
        half = size / 2
        ticks = np.arange(-half, half + step / 2, step)
        points, lines = [], []
        for t in ticks:
            points += [(cx + t, cy - half, z), (cx + t, cy + half, z)]
            points += [(cx - half, cy + t, z), (cx + half, cy + t, z)]
        for k in range(0, len(points), 2):
            lines += [2, k, k + 1]
        grid = pv.PolyData(np.array(points, dtype=float), lines=np.array(lines))
        self.plotter.add_mesh(
            grid,
            color=PLATE_GRID,
            opacity=0.35,
            name="plate_grid",
            pickable=False,
            lighting=False,
        )
        origin = np.array([cx - half, cy - half, z + lift])
        length = 0.15 * size
        for axis, colour in enumerate(AXIS_COLOURS):
            tip = origin.copy()
            tip[axis] += length
            self.plotter.add_mesh(
                pv.Line(origin, tip),
                color=colour,
                line_width=3,
                name=f"plate_axis_{'xyz'[axis]}",
                pickable=False,
                lighting=False,
            )

    # ----- symbols of supports and loads -----

    def _sample_points(self, triangles: np.ndarray, count: int = 9):
        """Up to ``count`` well spread triangle centres of ``triangles``, with normals."""
        faces = self.mesh.regular_faces[triangles]
        corners = self.mesh.points[faces]
        centres = corners.mean(axis=1)
        normals = np.cross(corners[:, 1] - corners[:, 0], corners[:, 2] - corners[:, 0])
        areas = np.linalg.norm(normals, axis=1)
        normals = normals / np.maximum(areas, 1e-300)[:, None]
        chosen = [int(np.argmax(areas))]
        distance = np.linalg.norm(centres - centres[chosen[0]], axis=1)
        while len(chosen) < min(count, len(triangles)) and distance.max() > 0:
            far = int(np.argmax(distance))
            chosen.append(far)
            distance = np.minimum(distance, np.linalg.norm(centres - centres[far], axis=1))
        return centres[chosen], normals[chosen]

    def clear_symbols(self, prefix: str = "symbol_") -> None:
        for name in [n for n in self.plotter.actors if n.startswith(prefix)]:
            self.plotter.remove_actor(name)

    def draw_symbol(
        self,
        name: str,
        kind: str,
        triangles: np.ndarray,
        vector: np.ndarray | None = None,
        label: str = "",
        render: bool = True,
    ) -> None:
        """Arrows for a load, cones for a fixed support, rollers for a sliding one."""
        if self.mesh is None or len(triangles) == 0:
            return
        points, normals = self._sample_points(np.asarray(triangles))
        size = 0.12 * float(np.linalg.norm(np.ptp(self.mesh.points, axis=0)))
        options = {"pickable": False, "lighting": True, "reset_camera": False}
        if kind in ("force", "pressure"):
            if kind == "force":
                if vector is None or not np.any(vector):
                    return
                directions = np.tile(vector / np.linalg.norm(vector), (len(points), 1))
            else:
                sign = (
                    1.0 if vector is None else float(np.sign(vector @ normals.mean(axis=0)) or -1)
                )
                directions = sign * normals
            tails = points - directions * size
            cloud = pv.PolyData(tails)
            cloud["d"] = directions
            arrow = pv.Arrow(tip_length=0.3, tip_radius=0.09, shaft_radius=0.03)
            glyphs = cloud.glyph(orient="d", scale=False, factor=size, geom=arrow)
            self.plotter.add_mesh(glyphs, color=SYMBOL_COLOURS["load"], name=name, **options)
            if label:
                self.plotter.add_point_labels(
                    tails[:1],
                    [label],
                    name=f"{name}_label",
                    font_size=12,
                    text_color=SYMBOL_COLOURS["load"],
                    shape_opacity=0.0,
                    show_points=False,
                    always_visible=True,
                    pickable=False,
                    reset_camera=False,
                )
        elif kind == "fixed":
            cloud = pv.PolyData(points)
            cloud["d"] = -normals
            cone = pv.Cone(center=(-0.5, 0, 0), direction=(1, 0, 0), height=1, radius=0.45)
            glyphs = cloud.glyph(orient="d", scale=False, factor=0.35 * size, geom=cone)
            self.plotter.add_mesh(glyphs, color=SYMBOL_COLOURS["support"], name=name, **options)
        else:
            radius = 0.1 * size
            spheres = pv.PolyData(points + normals * radius).glyph(
                scale=False,
                factor=radius,
                geom=pv.Sphere(radius=1, theta_resolution=12, phi_resolution=12),
            )
            self.plotter.add_mesh(spheres, color=SYMBOL_COLOURS["support"], name=name, **options)
        if render:
            self.plotter.render()

    def draw_bolt(self, name: str, hole, force=None, label: str = "", render=True) -> None:
        """A bolt: a rod along the hole's axis, longer than the hole, and the force it
        carries as an arrow to its middle."""
        if self.mesh is None:
            return
        options = {"pickable": False, "lighting": True, "reset_camera": False}
        rod = pv.Cylinder(
            center=hole.centre,
            direction=hole.axis,
            radius=0.8 * hole.radius,
            height=hole.length + 3 * hole.radius,
        )
        self.plotter.add_mesh(rod, color="#8e44ad", opacity=0.85, name=name, **options)
        size = 0.12 * float(np.linalg.norm(np.ptp(self.mesh.points, axis=0)))
        if force is not None and np.any(force):
            direction = force / np.linalg.norm(force)
            arrow = pv.Arrow(
                start=hole.centre - direction * size,
                direction=direction,
                scale=size,
                tip_length=0.3,
                tip_radius=0.09,
                shaft_radius=0.03,
            )
            colour = SYMBOL_COLOURS["load"]
            self.plotter.add_mesh(arrow, color=colour, name=f"{name}_arrow", **options)
        if label:
            self.plotter.add_point_labels(
                hole.centre[None, :] + hole.axis * hole.length,
                [label],
                name=f"{name}_label",
                font_size=12,
                text_color="#8e44ad",
                shape_opacity=0.0,
                show_points=False,
                always_visible=True,
                pickable=False,
                reset_camera=False,
            )
        if render:
            self.plotter.render()

    def set_marks(self, marks: np.ndarray) -> None:
        """Per triangle: 0 part, 1 selected, 2 support, 3 load."""
        if self.mesh is not None:
            self.mesh.cell_data["marks"][:] = marks
            self.mesh.Modified()
            self.plotter.render()

    def _on_press(self, *_) -> None:
        self._press = self.plotter.iren.get_event_position()

    def _on_release(self, *_) -> None:
        start, self._press = self._press, None
        if start is None or self.mesh is None:
            return
        x, y = self.plotter.iren.get_event_position()
        if abs(x - start[0]) > CLICK_TOLERANCE_PX or abs(y - start[1]) > CLICK_TOLERANCE_PX:
            return  # a drag rotates the view
        shift = bool(self.plotter.iren.interactor.GetShiftKey())
        # VTK is not told about Alt by the Qt widget: ask Qt.
        modifiers = QGuiApplication.keyboardModifiers()
        self.last_alt = bool(modifiers & Qt.KeyboardModifier.AltModifier)
        if self.picker.Pick(x, y, 0, self.plotter.renderer) and self.picker.GetCellId() >= 0:
            self.picked_dataset = pv.wrap(self.picker.GetDataSet())
            self.triangle_clicked.emit(int(self.picker.GetCellId()), shift)
        elif not shift:
            self.background_clicked.emit()


class PreferencesDialog(QDialog):
    """Preferences in tabs, as the slicers have them: General, Units and 3D view."""

    def __init__(self, preferences: Preferences, parent=None):
        super().__init__(parent)
        self.setWindowTitle(self.tr("Preferences"))
        self.setMinimumWidth(380)
        outer = QVBoxLayout(self)
        self.tabs = QTabWidget()
        outer.addWidget(self.tabs)

        general = QWidget()
        form = QFormLayout(general)
        self.language = self._combo(LANGUAGES, preferences.language, translate=True)
        self.theme = self._combo({t: t for t in THEMES}, preferences.theme, translate=True)
        self.decimal = self._combo(DECIMALS, preferences.decimal, translate=True)
        form.addRow(self.tr("Language"), self.language)
        form.addRow(self.tr("Theme"), self.theme)
        form.addRow(self.tr("Decimal separator"), self.decimal)
        self.tabs.addTab(general, self.tr("General"))

        units = QWidget()
        form = QFormLayout(units)
        self.units: dict[str, QComboBox] = {}
        labels = {
            "length": self.tr("Length"),
            "force": self.tr("Force"),
            "stress": self.tr("Stress"),
            "temperature": self.tr("Temperature"),
        }
        for kind, choices in UNIT_CHOICES.items():
            combo = self._combo({u: u for u in choices}, preferences.units[kind])
            self.units[kind] = combo
            form.addRow(labels[kind], combo)
        self.tabs.addTab(units, self.tr("Units"))

        view = QWidget()
        form = QFormLayout(view)
        self.navigator = QCheckBox(self.tr("Show the navigation axes in the corner"))
        self.navigator.setChecked(preferences.navigator)
        self.orthographic = QCheckBox(self.tr("Orthographic camera (no perspective)"))
        self.orthographic.setChecked(preferences.orthographic)
        form.addRow(self.navigator)
        form.addRow(self.orthographic)
        self.tabs.addTab(view, self.tr("3D view"))

        buttons = QDialogButtonBox(
            QDialogButtonBox.StandardButton.Ok | QDialogButtonBox.StandardButton.Cancel
        )
        buttons.accepted.connect(self.accept)
        buttons.rejected.connect(self.reject)
        outer.addWidget(buttons)

    def _combo(self, options: dict[str, str], current: str, translate: bool = False):
        combo = QComboBox()
        names = {"System": self.tr("System"), "dark": self.tr("dark"), "light": self.tr("light")}
        for key, label in options.items():
            combo.addItem(names.get(label, label) if translate else label, key)
        combo.setCurrentIndex(max(0, combo.findData(current)))
        return combo

    def preferences(self) -> Preferences:
        return Preferences(
            language=self.language.currentData(),
            theme=self.theme.currentData(),
            decimal=self.decimal.currentData(),
            units={kind: combo.currentData() for kind, combo in self.units.items()},
            navigator=self.navigator.isChecked(),
            orthographic=self.orthographic.isChecked(),
        )


class ShortcutGuard(QObject):
    """Keeps the one-key shortcuts out of the way: in a text field the keys type, and
    Tab and Space only act from the 3D view (elsewhere they move the focus and press
    buttons, as usual)."""

    def __init__(self, view: QWidget, parent=None):
        super().__init__(parent)
        self.view = view

    def eventFilter(self, watched, event) -> bool:
        if event.type() != QEvent.Type.ShortcutOverride or not isinstance(watched, QWidget):
            return False
        # The event goes up from the focus widget to its parents: judge it once, there.
        focus = QApplication.focusWidget()
        if focus is not None and watched is not focus:
            return False
        modifiers = event.modifiers() & ~Qt.KeyboardModifier.KeypadModifier
        if modifiers not in (Qt.KeyboardModifier.NoModifier, Qt.KeyboardModifier.ShiftModifier):
            return False
        key = event.key()
        if (
            isinstance(watched, _TEXT_INPUTS)
            or (isinstance(watched, QComboBox) and watched.isEditable())
        ) and (event.text() or key in (Qt.Key.Key_Delete, Qt.Key.Key_Backspace)):
            event.accept()
            return True
        if key in (Qt.Key.Key_Tab, Qt.Key.Key_Backtab, Qt.Key.Key_Space):
            inside = watched is self.view or self.view.isAncestorOf(watched)
            if not inside and watched is not self.view.window():
                event.accept()
                return True
        return False


class MainWindow(QMainWindow):
    #: Emitted with the path of a project that was opened.
    project_opened = Signal(str)

    def __init__(self, settings: QSettings | None = None):
        super().__init__()
        self.settings = settings or QSettings()
        self.preferences = load_preferences(self.settings)
        self.model = None  # the open 3MF (Model3MF)
        self.resize(1400, 900)

        flags = QtAds.CDockManager.eConfigFlag
        QtAds.CDockManager.setConfigFlag(flags.OpaqueSplitterResize, True)
        QtAds.CDockManager.setConfigFlag(flags.HideSingleCentralWidgetTitleBar, True)
        # A fixed sidebar, as the slicers have, not an IDE: no close, float or tab-list
        # buttons on the panels (they open and close from View > Panels).
        for flag in (
            flags.DockAreaHasCloseButton,
            flags.DockAreaHasUndockButton,
            flags.DockAreaHasTabsMenuButton,
            flags.ActiveTabHasCloseButton,
        ):
            QtAds.CDockManager.setConfigFlag(flag, False)
        # Home and the panels share the centre; the tabs on top switch between them.
        self.pages = QStackedWidget()
        self.home = HomePage(self.settings)
        self.home.browse_requested.connect(self._ask_open)
        self.home.open_requested.connect(self.open_project)
        self.home.tutorial_requested.connect(lambda: self.tutorial.start())
        self.home.recent_cleared.connect(self._fill_recent_menu)
        self.pages.addWidget(self.home)
        self.docks = QtAds.CDockManager(self.pages)
        self.pages.addWidget(self.docks)
        self.setCentralWidget(self.pages)
        self.showing_home = True
        self._ads_style = self.docks.styleSheet()
        self.view = View3D()
        self.view_dock = self._dock("view", self.view)
        central = self.docks.setCentralWidget(self.view_dock)
        self.project_tree = QTreeWidget()
        self.project_tree.setHeaderHidden(True)
        self.project_tree.setObjectName("projectTree")
        self.project_tree.itemSelectionChanged.connect(self._object_selected)
        self.project_dock = self._dock("project", self.project_tree)
        left = self.docks.addDockWidget(
            QtAds.DockWidgetArea.LeftDockWidgetArea, self.project_dock, central
        )
        self.load_panel = LoadCasePanel()
        self.load_panel.items_changed.connect(self._conditions_changed)
        self.load_panel.edit_requested.connect(self.edit_condition)
        self.load_panel.highlighted.connect(lambda _: self._refresh_marks())
        self.load_panel.failed.connect(self._analysis_failed)
        self.load_panel.notices_elsewhere = True
        self.condition_dialog = ConditionDialog(self.load_panel, self)
        self.condition_dialog.preview_changed.connect(self._draw_preview)
        self.condition_dialog.closed.connect(self._condition_closed)
        self.properties_dock = self._dock("properties", self.load_panel)
        self._keep_width(self.properties_dock, SIDEBAR_MIN_WIDTH)
        self.surface: SurfaceMesh | None = None
        self.face_seeds: list[int] = []
        self.face_regions: list[np.ndarray] = []
        self.view.triangle_clicked.connect(self.pick_triangle)
        self.view.background_clicked.connect(self.clear_selection)
        self.docks.addDockWidget(
            QtAds.DockWidgetArea.BottomDockWidgetArea, self.properties_dock, left
        )
        self.results_panel = ResultsPanel(self.view.plotter)
        self.results_panel.back_to_model.connect(self.show_model)
        self._link_results_overlays()
        self.results_dock = self._dock("results", self.results_panel)
        self._keep_width(self.results_dock, RESULTS_MIN_WIDTH)
        self.docks.addDockWidget(
            QtAds.DockWidgetArea.RightDockWidgetArea, self.results_dock, central
        )
        self.results_dock.toggleView(False)
        self.showing_results = False
        self.load_panel.finished.connect(self.open_results)
        self.load_panel.compared.connect(self.open_comparison)
        self.load_panel.recommend_button.clicked.connect(self.ask_recommendation)
        self.load_panel.recommended.connect(self.open_recommendation)
        self.recommendation_dialog = None
        self.comparison_dialog = None
        self.log = QPlainTextEdit()
        self.log.setReadOnly(True)
        self.log.setObjectName("log")
        self.log_dock = self._dock("log", self.log)
        self.docks.addDockWidget(QtAds.DockWidgetArea.BottomDockWidgetArea, self.log_dock, central)
        self._build_menus()
        self._build_topbar()
        self.apply_preferences(self.preferences, save=False)
        state = self.settings.value(LAYOUT_KEY)
        if isinstance(state, QByteArray) and not state.isEmpty():
            self.docks.restoreState(state)
        else:  # first start: a narrow project list over the study, no log
            self.log_dock.toggleView(False)
            self.docks.setSplitterSizes(left, [150, 700])
        self.results_dock.toggleView(False)  # there are no results yet
        self.statusBar()
        self.shortcut_guard = ShortcutGuard(self.view, self)
        QApplication.instance().installEventFilter(self.shortcut_guard)
        self.speed_dial = SpeedDial(self.commands, self)
        self.tutorial = Tutorial(self, self.settings)
        self._tutorial_offered = False
        self.retranslate()
        self.show_home()
        QTimer.singleShot(3000, self.check_updates)

    def _dock(self, name: str, widget: QWidget) -> QtAds.CDockWidget:
        dock = QtAds.CDockWidget(self.docks, name)
        dock.setObjectName(name)
        dock.setWidget(widget)
        area = dock.findChild(QScrollArea)
        if area is not None:  # panels follow the width of the dock, without scrolling sideways
            area.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
            area.setFrameShape(QFrame.Shape.NoFrame)
        features = QtAds.CDockWidget.DockWidgetFeature
        dock.setFeature(features.DockWidgetClosable, name != "view")
        dock.setFeature(features.DockWidgetFloatable, False)
        dock.setFeature(features.DockWidgetMovable, False)
        return dock

    @staticmethod
    def _keep_width(dock: QtAds.CDockWidget, width: int) -> None:
        """The dock never narrower than ``width``, even from a saved layout."""
        modes = QtAds.CDockWidget.eMinimumSizeHintMode
        dock.setMinimumSizeHintMode(modes.MinimumSizeHintFromDockWidgetMinimumSize)
        dock.setMinimumWidth(width)

    def _action(self, slot, keys=(), checkable: bool = False, menu: QMenu | None = None):
        action = QAction(self)
        if keys:
            action.setShortcuts([QKeySequence(k) for k in keys])
        action.setCheckable(checkable)
        action.triggered.connect(slot)
        if menu is not None:
            menu.addAction(action)
        return action

    def _build_menus(self) -> None:
        """File, Edit, View and Help, with the slicers' shortcuts."""
        bar = self.menuBar()
        self.file_menu = bar.addMenu("")
        self.open_action = self._action(self._ask_open, menu=self.file_menu)
        self.open_action.setShortcut(QKeySequence.StandardKey.Open)
        self.recent_menu = self.file_menu.addMenu("")
        self.file_menu.addSeparator()
        # Exports of the results shown (pedido 29).
        self.report_action = self._action(self.export_report, menu=self.file_menu)
        self.report_action.setShortcut(QKeySequence("Ctrl+Shift+E"))
        self.maps_action = self._action(self.export_maps, menu=self.file_menu)
        self.vtk_action = self._action(self.export_fields, menu=self.file_menu)
        self.file_menu.addSeparator()
        self.quit_action = self._action(self.close, menu=self.file_menu)
        self.quit_action.setShortcut(QKeySequence.StandardKey.Quit)
        self.quit_action.setMenuRole(QAction.MenuRole.QuitRole)

        self.edit_menu = bar.addMenu("")
        self.delete_action = self._action(
            self.delete_condition, ("Del", "Backspace"), menu=self.edit_menu
        )
        self.clear_selection_action = self._action(self.clear_selection, menu=self.edit_menu)
        self.edit_menu.addSeparator()
        self.search_action = self._action(self.search_parameter, menu=self.edit_menu)
        self.search_action.setShortcut(QKeySequence.StandardKey.Find)
        self.speed_dial_action = self._action(
            lambda: self.speed_dial.open(), ("Space",), menu=self.edit_menu
        )
        self.edit_menu.addSeparator()
        self.preferences_action = self._action(self.edit_preferences, menu=self.edit_menu)
        self.preferences_action.setShortcut(QKeySequence.StandardKey.Preferences)
        self.preferences_action.setMenuRole(QAction.MenuRole.PreferencesRole)

        self.view_menu = bar.addMenu("")
        self.home_action = self._action(self.show_home, menu=self.view_menu)
        self.switch_action = self._action(self.switch_tab, ("Tab",), menu=self.view_menu)
        self.view_menu.addSeparator()
        self.view_actions: dict[str, QAction] = {}
        for name in VIEWS:
            self.view_actions[name] = self._action(
                lambda _=False, n=name: self.view.show_view(n),
                (VIEW_KEYS[name],),
                menu=self.view_menu,
            )
        self.fit_action = self._action(self.view.fit, ("Z",), menu=self.view_menu)
        self.view_menu.addSeparator()
        self.navigator_action = self._action(
            lambda on: self._set_view_preference(navigator=on), checkable=True, menu=self.view_menu
        )
        self.orthographic_action = self._action(
            lambda on: self._set_view_preference(orthographic=on),
            checkable=True,
            menu=self.view_menu,
        )
        self.view_menu.addSeparator()
        self.panels_menu = self.view_menu.addMenu("")
        for dock in (self.project_dock, self.properties_dock, self.results_dock, self.log_dock):
            self.panels_menu.addAction(dock.toggleViewAction())

        self.help_menu = bar.addMenu("")
        self.shortcuts_action = self._action(
            self.show_shortcuts, ("?", "Shift+?"), menu=self.help_menu
        )
        self.tutorial_action = self._action(lambda: self.tutorial.start(), menu=self.help_menu)
        self.help_menu.addSeparator()
        self.feedback_action = self._action(self.send_feedback, menu=self.help_menu)
        self.updates_action = self._action(
            lambda: self.check_updates(quiet=False), menu=self.help_menu
        )
        self.license_action = self._action(self.show_license, menu=self.help_menu)
        self.about_action = self._action(self._about, menu=self.help_menu)
        self.about_action.setMenuRole(QAction.MenuRole.AboutRole)
        self._fill_recent_menu()

    def _fill_recent_menu(self) -> None:
        menu = self.recent_menu
        menu.clear()
        paths = recent_projects(self.settings)
        for path in paths:
            action = menu.addAction(Path(path).name)
            action.setToolTip(path)
            action.setStatusTip(path)
            action.triggered.connect(lambda _=False, p=path: self.open_project(p))
        if paths:
            menu.addSeparator()
        self.clear_recent_action = menu.addAction(self.tr("Clear the list"))
        self.clear_recent_action.setEnabled(bool(paths))
        self.clear_recent_action.triggered.connect(self._clear_recent)
        menu.setEnabled(True)

    def _clear_recent(self) -> None:
        forget_projects(self.settings)
        self._fill_recent_menu()
        self.home.refresh()

    def _build_topbar(self) -> None:
        """The dark bar on top, as in the slicers: open, the Prepare / Results tabs and,
        on the right, the rounded Calculate button."""
        bar = QToolBar()
        bar.setObjectName("topbar")
        bar.setMovable(False)
        bar.setFloatable(False)
        bar.setIconSize(QSize(18, 18))
        bar.toggleViewAction().setVisible(False)
        self.addToolBar(Qt.ToolBarArea.TopToolBarArea, bar)
        self.topbar = bar
        brand = QLabel("FEA3D")
        brand.setObjectName("brand")
        bar.addWidget(brand)
        self.home_tab = QToolButton()
        self.home_tab.setProperty("tab", True)
        self.home_tab.setCheckable(True)
        self.home_tab.setIcon(icon("home", "#e8eaea", "#7c8486"))
        self.home_tab.setToolButtonStyle(Qt.ToolButtonStyle.ToolButtonTextBesideIcon)
        self.home_tab.clicked.connect(self.show_home)
        self.open_button = QToolButton()
        self.open_button.clicked.connect(self._ask_open)
        self.preferences_button = QToolButton()
        self.preferences_button.clicked.connect(self.edit_preferences)
        for button, name in ((self.open_button, "open"), (self.preferences_button, "settings")):
            button.setIcon(icon(name, "#e8eaea", "#7c8486"))
            bar.addWidget(button)
        bar.addWidget(self._gap(18))
        bar.addWidget(self.home_tab)
        self.prepare_tab = QToolButton()
        self.prepare_tab.clicked.connect(self.show_model)
        self.results_tab = QToolButton()
        self.results_tab.clicked.connect(self.show_results)
        for tab in (self.prepare_tab, self.results_tab):
            tab.setProperty("tab", True)
            tab.setCheckable(True)
            bar.addWidget(tab)
        spacer = QWidget()
        spacer.setSizePolicy(spacer.sizePolicy().Policy.Expanding, spacer.sizePolicy().Policy.Fixed)
        bar.addWidget(self._gap(18))
        # Supports and loads, as in CAD simulation tools: a menu each, then a dialog.
        self.supports_button = QToolButton()
        self.loads_button = QToolButton()
        self.fixed_action = QAction(self)
        self.sliding_action = QAction(self)
        self.force_action = QAction(self)
        self.pressure_action = QAction(self)
        self.bolt_action = QAction(self)
        for button, actions, glyph in (
            (self.supports_button, (self.fixed_action, self.sliding_action), "anchor"),
            (
                self.loads_button,
                (self.force_action, self.pressure_action, self.bolt_action),
                "arrow",
            ),
        ):
            menu = QMenu(button)
            menu.addActions(list(actions))
            button.setMenu(menu)
            button.setPopupMode(QToolButton.ToolButtonPopupMode.InstantPopup)
            button.setToolButtonStyle(Qt.ToolButtonStyle.ToolButtonTextBesideIcon)
            button.setIcon(icon(glyph, "#e8eaea", "#7c8486"))
            bar.addWidget(button)
        for action, kind in (
            (self.fixed_action, "fixed"),
            (self.sliding_action, "sliding"),
            (self.force_action, "force"),
            (self.pressure_action, "pressure"),
            (self.bolt_action, "bolt"),
        ):
            action.triggered.connect(lambda _=False, k=kind: self.new_condition(k))
            action.setIcon(icon(KIND_ICONS[kind], KIND_COLOURS[kind]))
        bar.addWidget(spacer)
        # While a calculation runs, its stage and progress show here, by Calculate.
        self.top_status = QLabel()
        self.top_status.setObjectName("topStatus")
        self.top_progress = QProgressBar()
        self.top_progress.setObjectName("topProgress")
        self.top_progress.setRange(0, 100)
        self.top_progress.setTextVisible(False)
        self.top_progress.setFixedWidth(140)
        self.job_actions = (
            bar.addWidget(self.top_status),
            bar.addWidget(self.top_progress),
            bar.addWidget(self._gap(10)),
        )
        for action in self.job_actions:
            action.setVisible(False)
        self.load_panel.job_state.connect(self._show_job_state)
        run = self.load_panel.run_button
        run.setObjectName("primary")
        run.setIcon(icon("play", "#ffffff", "#9aa0a2", size=14))
        bar.addWidget(run)
        self._sync_tabs()

    @staticmethod
    def _gap(width: int) -> QWidget:
        gap = QWidget()
        gap.setFixedWidth(width)
        return gap

    def _show_job_state(self, running: bool, percent: int, text: str) -> None:
        """The stage and progress of a running calculation, in the top bar."""
        for action in self.job_actions:
            action.setVisible(running)
        if running:
            self.top_status.setText(text)
            self.top_progress.setValue(percent)

    def _sync_tabs(self) -> None:
        self.results_tab.setEnabled(self.results_panel.grid is not None)
        self.home_tab.setChecked(self.showing_home)
        self.prepare_tab.setChecked(not self.showing_home and not self.showing_results)
        self.results_tab.setChecked(not self.showing_home and self.showing_results)
        preparing = not self.showing_home and not self.showing_results
        for button in (self.supports_button, self.loads_button):
            button.setEnabled(preparing and self.surface is not None)
        if hasattr(self, "report_action"):
            has_results = self.results_panel.folder is not None
            for action in (self.report_action, self.maps_action, self.vtk_action):
                action.setEnabled(has_results)
        if hasattr(self, "delete_action"):
            self.delete_action.setEnabled(preparing)
            self.clear_selection_action.setEnabled(preparing)
            for action in [*self.view_actions.values(), self.fit_action]:
                action.setEnabled(not self.showing_home)
        showing = not self.showing_home and self.showing_results
        self.view.legend.setVisible(showing)
        self.view.height_slider.setVisible(showing)
        if showing:
            self.view.place_overlays()

    def retranslate(self) -> None:
        self.setWindowTitle(self.tr("FEA3D"))
        self.home_tab.setText(self.tr("Home"))
        self.prepare_tab.setText(self.tr("Prepare"))
        self.results_tab.setText(self.tr("Results"))
        self.open_button.setToolTip(self.tr("Open 3MF…"))
        self.preferences_button.setToolTip(self.tr("Preferences…"))
        self.view_dock.setWindowTitle(self.tr("3D view"))
        self.project_dock.setWindowTitle(self.tr("Project"))
        self.properties_dock.setWindowTitle(self.tr("Study"))
        self.supports_button.setText(self.tr("Supports"))
        self.loads_button.setText(self.tr("Loads"))
        self.fixed_action.setText(self.tr("Fixed"))
        self.sliding_action.setText(self.tr("Sliding"))
        self.force_action.setText(self.tr("Force"))
        self.pressure_action.setText(self.tr("Pressure"))
        self.bolt_action.setText(self.tr("Bolt"))
        self.log_dock.setWindowTitle(self.tr("Log"))
        self.results_dock.setWindowTitle(self.tr("Results"))
        self.file_menu.setTitle(self.tr("&File"))
        self.open_action.setText(self.tr("Open 3MF…"))
        self.recent_menu.setTitle(self.tr("Recent projects"))
        self.report_action.setText(self.tr("Export PDF report…"))
        self.maps_action.setText(self.tr("Export maps as PNG…"))
        self.vtk_action.setText(self.tr("Export fields for ParaView…"))
        self.quit_action.setText(self.tr("Quit"))
        self.edit_menu.setTitle(self.tr("&Edit"))
        self.delete_action.setText(self.tr("Delete support or load"))
        self.clear_selection_action.setText(self.tr("Clear the selection"))
        self.search_action.setText(self.tr("Search parameter…"))
        self.speed_dial_action.setText(self.tr("Speed dial…"))
        self.preferences_action.setText(self.tr("Preferences…"))
        self.view_menu.setTitle(self.tr("&View"))
        self.home_action.setText(self.tr("Home"))
        self.switch_action.setText(self.tr("Switch Prepare / Results"))
        names = {
            "iso": self.tr("Isometric view"),
            "top": self.tr("Top view"),
            "bottom": self.tr("Bottom view"),
            "front": self.tr("Front view"),
            "rear": self.tr("Rear view"),
            "left": self.tr("Left view"),
            "right": self.tr("Right view"),
        }
        for name, action in self.view_actions.items():
            action.setText(names[name])
        self.fit_action.setText(self.tr("Fit the part in the view"))
        self.navigator_action.setText(self.tr("Navigation axes"))
        self.orthographic_action.setText(self.tr("Orthographic camera"))
        self.panels_menu.setTitle(self.tr("Panels"))
        self.help_menu.setTitle(self.tr("&Help"))
        self.shortcuts_action.setText(self.tr("Keyboard shortcuts"))
        self.about_action.setText(self.tr("About FEA3D"))
        self.tutorial_action.setText(self.tr("Tutorial"))
        self.feedback_action.setText(self.tr("Send feedback…"))
        self.updates_action.setText(self.tr("Check for updates"))
        self.license_action.setText(self.tr("Licence…"))
        self._fill_recent_menu()
        self._update_notices()
        if self.model is None:
            self.statusBar().showMessage(self.tr("Open a 3MF project to start."))

    def showEvent(self, event) -> None:
        super().showEvent(event)
        if not self._tutorial_offered:
            self._tutorial_offered = True
            if not self.settings.value(SETTINGS_KEY, False, type=bool):
                QTimer.singleShot(500, self.tutorial.start)

    def resizeEvent(self, event) -> None:
        super().resizeEvent(event)
        if self.tutorial.active:
            self.tutorial.place()
        self._place_dialog()

    def moveEvent(self, event) -> None:
        super().moveEvent(event)
        self._place_dialog()

    def keyPressEvent(self, event) -> None:
        if self.condition_dialog.active and event.key() == Qt.Key.Key_Escape:
            self.condition_dialog.cancel()
            return
        if self.condition_dialog.active and event.key() in (Qt.Key.Key_Return, Qt.Key.Key_Enter):
            self.condition_dialog.accept()
            return
        super().keyPressEvent(event)

    def changeEvent(self, event) -> None:
        if event.type() == QEvent.Type.LanguageChange:
            self.retranslate()
        super().changeEvent(event)

    def apply_preferences(self, preferences: Preferences, save: bool = True) -> None:
        self.preferences = preferences
        app = QApplication.instance()
        apply_theme(app, preferences.theme)
        # The application's new style sheet reaches the docks later, from the event loop,
        # and would cover theirs: set it now and once more after that.
        self._style_docks()
        QTimer.singleShot(0, self._style_docks)
        self.view.set_theme(preferences.theme)
        self.view.set_navigator(preferences.navigator)
        self.view.set_orthographic(preferences.orthographic)
        for action, on in (
            (self.navigator_action, preferences.navigator),
            (self.orthographic_action, preferences.orthographic),
        ):
            action.blockSignals(True)
            action.setChecked(on)
            action.blockSignals(False)
        self.load_panel.set_preferences(preferences)
        self.results_panel.set_preferences(preferences)
        install_language(preferences.language_code())
        if save:
            save_preferences(preferences, self.settings)

    def _style_docks(self) -> None:
        sheet = self._ads_style + dock_style_sheet(colours(self.preferences.theme))
        self.docks.setStyleSheet("")
        self.docks.setStyleSheet(sheet)

    def _set_view_preference(self, **changes) -> None:
        self.apply_preferences(replace(self.preferences, **changes))

    def edit_preferences(self) -> None:
        dialog = PreferencesDialog(self.preferences, self)
        if dialog.exec() == QDialog.DialogCode.Accepted:
            self.apply_preferences(dialog.preferences())

    def message(self, text: str) -> None:
        self.log.appendPlainText(text)
        self.statusBar().showMessage(text, 8000)

    def _ask_open(self) -> None:
        path, _ = QFileDialog.getOpenFileName(
            self, self.tr("Open 3MF"), "", self.tr("3MF projects (*.3mf)")
        )
        if path:
            self.open_project(path)

    def open_project(self, path: str | Path) -> bool:
        from fea3d.core.slicer.model3mf import read_3mf

        try:
            self.model = read_3mf(path)
        except (OSError, ValueError) as error:
            QMessageBox.warning(self, self.tr("Cannot open the file"), str(error))
            return False
        self.project_tree.clear()
        root = QTreeWidgetItem([Path(path).name])
        self.project_tree.addTopLevelItem(root)
        for obj in self.model.objects:
            item = QTreeWidgetItem([obj.name])
            item.setData(0, Qt.ItemDataRole.UserRole, obj.id)
            root.addChild(item)
        root.setExpanded(True)
        self.view.notifications.keep("open:", set())
        for k, warning in enumerate(self.model.warnings):
            self.message(warning)
            self.view.notifications.notify(
                f"open:{k}", warning, "warning", self.tr("Show the log"), self._show_log
            )
        self.message(self.tr("Opened {0}").format(Path(path).name))
        remember_project(self.settings, path)
        self._fill_recent_menu()
        self.home.refresh()
        self.show_model()
        if self.model.objects:
            root.child(0).setSelected(True)
        self.project_opened.emit(str(path))
        return True

    def current_object(self):
        items = self.project_tree.selectedItems()
        if self.model is None or not items:
            return None
        object_id = items[0].data(0, Qt.ItemDataRole.UserRole)
        return None if object_id is None else self.model.object(object_id)

    def _object_selected(self) -> None:
        obj = self.current_object()
        if obj is None:
            return
        mesh = obj.mesh()
        self.surface = SurfaceMesh(mesh)
        self.view.show_surface(mesh.vertices, mesh.faces)
        self.face_seeds, self.face_regions = [], []
        if self.condition_dialog.active:
            self.condition_dialog.cancel()
        self.load_panel.surface = mesh
        self.load_panel.set_object(self.model.path, obj.id)
        self._conditions_changed()
        self._sync_tabs()

    def open_results(self, folder: str) -> None:
        """Show the results of a finished analysis."""
        self.results_panel.load(folder)
        self.show_results()
        self.message(self.tr("Results in {0}").format(folder))

    def open_comparison(self, folder: str) -> None:
        """Show the six orientations side by side."""
        from fea3d.compute.compare import read_comparison
        from fea3d.ui.comparison_dialog import ComparisonDialog

        rows = read_comparison(folder)
        self.comparison_dialog = ComparisonDialog(rows, self.preferences, self)
        self.comparison_dialog.row_opened.connect(self.open_results)
        self.comparison_dialog.show()
        self.message(self.tr("Orientations compared in {0}").format(folder))

    # ----- exports of the results (pedido 29) -----

    def _results_folder(self) -> Path | None:
        folder = self.results_panel.folder
        if folder is None:
            QMessageBox.information(self, self.tr("No results"), self.tr("Calculate first."))
        return folder

    def export_report(self, path: str | None = None) -> Path | None:
        """The PDF report of the results shown (maps, inputs, critical points, notes)."""
        from fea3d import licensing
        from fea3d.report import write_report

        folder = self._results_folder()
        if folder is None:
            return None
        if not licensing.allowed("report"):
            QMessageBox.information(
                self, self.tr("Licence"), self.tr("Your licence does not include reports.")
            )
            return None
        if not path:
            path, _ = QFileDialog.getSaveFileName(
                self, self.tr("Export PDF report"), str(folder / "report.pdf"), "PDF (*.pdf)"
            )
        if not path:
            return None
        QApplication.setOverrideCursor(Qt.CursorShape.WaitCursor)
        try:
            out = write_report(folder, path, language=self.preferences.language_code())
        except Exception as error:  # a report must never take the app down
            QMessageBox.warning(self, self.tr("Cannot export"), str(error))
            return None
        finally:
            QApplication.restoreOverrideCursor()
        self.message(self.tr("Report saved: {0}").format(out))
        return out

    def export_maps(self, directory: str | None = None) -> list[Path]:
        from fea3d.report import render_maps

        folder = self._results_folder()
        if folder is None:
            return []
        if not directory:
            directory = QFileDialog.getExistingDirectory(
                self, self.tr("Export maps as PNG"), str(folder)
            )
        if not directory:
            return []
        maps = render_maps(folder, directory, language=self.preferences.language_code())
        self.message(self.tr("{0} maps saved in {1}").format(len(maps), directory))
        return list(maps.values())

    def export_fields(self, path: str | None = None) -> Path | None:
        from fea3d.report import export_vtk

        folder = self._results_folder()
        if folder is None:
            return None
        if not path:
            path, _ = QFileDialog.getSaveFileName(
                self,
                self.tr("Export fields for ParaView"),
                str(folder / "fields.vtk"),
                self.tr("VTK (*.vtk *.vtu)"),
            )
        if not path:
            return None
        out = export_vtk(folder, path)
        self.message(self.tr("Fields saved: {0}").format(out))
        return out

    # ----- licence, updates and feedback (pedidos 40-42) -----

    def show_license(self) -> None:
        from fea3d import licensing

        try:
            licence = licensing.current()
            text = self.tr("Plan: {0}").format(licence.name or licence.plan)
            if licence.expiry is not None:
                text += "\n" + self.tr("Valid until {0}").format(licence.expiry.date())
        except licensing.LicenseError as error:
            text = str(error)
        if licensing.PUBLIC_KEY:
            key, ok = QInputDialog.getText(
                self, self.tr("Licence"), text + "\n\n" + self.tr("Licence key:")
            )
            if ok and key.strip():
                try:
                    licensing.install(key)
                    self.message(self.tr("Licence installed."))
                except licensing.LicenseError as error:
                    QMessageBox.warning(self, self.tr("Licence"), str(error))
        else:
            QMessageBox.information(
                self,
                self.tr("Licence"),
                self.tr("This is the beta: every feature is on, no licence needed."),
            )

    def check_updates(self, quiet: bool = True) -> None:
        """Ask the update feed in the background; a notice when there is a newer FEA3D."""
        import threading

        from fea3d.updates import check

        def work():
            release = check()
            QTimer.singleShot(0, self, lambda: self._update_found(release, quiet))

        threading.Thread(target=work, daemon=True).start()

    def _update_found(self, release, quiet: bool) -> None:
        if release is None:
            if not quiet:
                self.message(self.tr("FEA3D is up to date."))
            return
        self.view.notifications.notify(
            "update",
            self.tr("FEA3D {0} is out.").format(release.version),
            "info",
            self.tr("Update"),
            lambda: self.install_update(release),
        )

    def install_update(self, release) -> None:
        """Download the new installer and open it: on the Mac, drag the new FEA3D over
        the old one in Applications; on Windows the installer replaces it."""
        import threading
        import webbrowser

        from fea3d.updates import download, open_installer

        self.message(self.tr("Downloading FEA3D {0}…").format(release.version))

        def work():
            try:
                path = download(release, Path.home() / "Downloads")
            except OSError:
                QTimer.singleShot(0, self, lambda: webbrowser.open(release.url))
                return
            QTimer.singleShot(0, self, lambda: open_installer(path))

        threading.Thread(target=work, daemon=True).start()

    def send_feedback(self) -> Path | None:
        from fea3d.feedback import write_feedback

        prompt = self.tr("What happened, or what would you change?")
        detail = self.tr("A zip goes to your Desktop: this text, the log, the results summary.")
        text, ok = QInputDialog.getMultiLineText(
            self, self.tr("Send feedback"), prompt + "\n" + detail
        )
        if not ok or not text.strip():
            return None
        folder = Path.home() / "Desktop"
        path = write_feedback(folder, text, self.log.toPlainText(), self.results_panel.folder)
        QMessageBox.information(
            self, self.tr("Send feedback"), self.tr("Saved {0}. Send it to us.").format(path.name)
        )
        return path

    def ask_recommendation(self) -> bool:
        """The goal of the recommendation (pedido 27), then run it."""
        from fea3d.ui.recommend_dialog import GoalDialog

        dialog = GoalDialog(self.preferences, self)
        if dialog.exec() != QDialog.DialogCode.Accepted:
            return False
        return self.load_panel.recommend(dialog.goal(), dialog.samples.value())

    def open_recommendation(self, folder: str) -> None:
        from fea3d.ui.recommend_dialog import RecommendationDialog

        panel = self.load_panel
        self.recommendation_dialog = RecommendationDialog(
            folder, panel.project, panel.object_id, self.preferences, self
        )
        self.recommendation_dialog.results_requested.connect(self.open_results)
        self.recommendation_dialog.show()
        self.message(self.tr("Settings recommended in {0}").format(folder))

    def show_results(self) -> None:
        """The Results tab: the maps of the last analysis, with their panel."""
        if self.results_panel.grid is None:
            self._sync_tabs()
            return
        if self.condition_dialog.active:
            self.condition_dialog.cancel()
        self._leave_home()
        self.showing_results = True
        self.view.clear_symbols()
        self.view.notifications.keep("issue:", set())
        self.results_dock.toggleView(True)
        self.results_dock.raise_()
        self.results_panel.update_view()
        self._sync_tabs()
        self._update_legend()

    def show_model(self) -> None:
        """Back from the results to the part and its load case (the Prepare tab)."""
        self._leave_home()
        was_showing = self.showing_results
        self.showing_results = False
        self._sync_tabs()
        self._update_notices()
        if not was_showing:
            return
        self.results_dock.toggleView(False)
        self.view.plotter.remove_actor("results")
        clear_critical(self.view.plotter)
        clear_scalar_bars(self.view.plotter)
        obj = self.current_object()
        if obj is not None:
            mesh = obj.mesh()
            self.view.show_surface(mesh.vertices, mesh.faces)
            self._conditions_changed()

    def show_home(self) -> None:
        """The Home tab: open a project or a recent one."""
        if self.condition_dialog.active:
            self.condition_dialog.cancel()
        self.showing_home = True
        self.home.refresh()
        self.pages.setCurrentWidget(self.home)
        self._sync_tabs()

    def _leave_home(self) -> None:
        if self.showing_home:
            self.showing_home = False
            self.pages.setCurrentWidget(self.docks)
            self._sync_tabs()

    def switch_tab(self) -> None:
        """Tab: from Prepare to Results and back (Home goes to Prepare)."""
        if self.showing_home or self.showing_results:
            self.show_model()
        elif self.results_panel.grid is not None:
            self.show_results()

    # ----- keyboard -----

    def search_parameter(self) -> None:
        """Cmd+F: the search field of the Study panel."""
        self.show_model()
        self.properties_dock.toggleView(True)
        self.properties_dock.raise_()
        self.load_panel.search.setFocus()
        self.load_panel.search.selectAll()

    def show_shortcuts(self) -> None:
        groups = [
            (menu.title(), [a for a in menu.actions() if not a.isSeparator() and a.menu() is None])
            for menu in (self.file_menu, self.edit_menu, self.view_menu, self.help_menu)
        ]
        groups.insert(
            2,
            (
                self.tr("Supports and loads"),
                [
                    self.fixed_action,
                    self.sliding_action,
                    self.force_action,
                    self.pressure_action,
                    self.bolt_action,
                ],
            ),
        )
        ShortcutsDialog(groups, self).exec()

    def condition_actions(self) -> list[QAction]:
        return [
            self.fixed_action,
            self.sliding_action,
            self.force_action,
            self.pressure_action,
            self.bolt_action,
        ]

    def commands(self) -> list[Command]:
        """What the speed dial offers: the menu commands, then the parameters."""
        found: list[Command] = []
        menus = (self.file_menu, self.edit_menu, self.view_menu, self.help_menu)
        actions = [a for m in menus for a in m.actions() if not a.isSeparator() and not a.menu()]
        actions += [
            self.fixed_action,
            self.sliding_action,
            self.force_action,
            self.pressure_action,
            self.bolt_action,
        ]
        for action in actions:
            if action.isEnabled() and action is not self.speed_dial_action and action.text():
                found.append(Command(plain(action.text()), action.trigger, shortcut_text(action)))
        for _, row in self.load_panel.parameter_rows():
            found.append(
                Command(
                    row.label.text(),
                    lambda r=row: self._jump_to(r.label.text()),
                    glyph="settings",
                )
            )
        return found

    def _jump_to(self, text: str) -> None:
        self.show_model()
        self.properties_dock.toggleView(True)
        self.properties_dock.raise_()
        self.load_panel.search.jump(text)

    def delete_condition(self) -> None:
        item = self.load_panel.current_item()
        if item is not None and not self.showing_results:
            self.load_panel.remove_item(item)

    # ----- notices and the results' overlays -----

    def _show_log(self) -> None:
        self._leave_home()
        self.log_dock.toggleView(True)
        self.log_dock.raise_()

    def _update_notices(self) -> None:
        """What is missing before calculating, as notices with a link to fix it."""
        area = self.view.notifications
        if self.surface is None or self.showing_results or self.showing_home:
            area.keep("issue:", set())
            return
        actions = {
            "support": (self.tr("Add a support"), lambda: self.new_condition("fixed")),
            "load": (self.tr("Add a load"), lambda: self.new_condition("force")),
        }
        keys = set()
        for code, text in self.load_panel.issues():
            key = f"issue:{code}"
            keys.add(key)
            if code.startswith("case:"):
                k = int(code.split(":")[1])
                action = (self.tr("Show"), lambda k=k: self.load_panel.set_case(k))
            elif code.startswith("zero:"):
                item = self.load_panel.item_by_uid(int(code.split(":")[1]))
                action = (self.tr("Edit"), lambda i=item: self.edit_condition(i))
            else:
                action = actions.get(code, ("", None))
            area.notify(key, text, "warning", *action)
        area.keep("issue:", keys)

    def _analysis_failed(self, message: str) -> None:
        self.view.notifications.notify(
            "failed",
            self.tr("The calculation failed: {0}").format(message),
            "error",
            self.tr("Show the log"),
            self._show_log,
        )

    def _link_results_overlays(self) -> None:
        legend, panel = self.view.legend, self.results_panel
        legend.field.setModel(panel.field.model())
        legend.field.currentIndexChanged.connect(panel.field.setCurrentIndex)
        panel.field.currentIndexChanged.connect(self._field_changed)
        self.view.height_slider.moved.connect(self._cut_at_height)
        panel.cut_box.toggled.connect(self._cut_toggled)

    def _field_changed(self, index: int) -> None:
        self._update_legend()

    def _field_changed_quietly(self, index: int) -> None:
        field = self.view.legend.field
        if field.currentIndex() != index:
            field.blockSignals(True)
            field.setCurrentIndex(index)
            field.blockSignals(False)

    def _update_legend(self) -> None:
        panel = self.results_panel
        self._field_changed_quietly(panel.field.currentIndex())
        self._fill_legend()
        if panel.grid is not None:
            low, high = panel.grid.bounds[4], panel.grid.bounds[5]
            slider = self.view.height_slider
            slider.format = lambda z: self.preferences.format(z, "length", 3)
            slider.set_range(low, high)
        self.view.place_overlays()

    def _fill_legend(self) -> None:
        """The answer in the legend: the safety factor big, its range, the two maxima."""
        legend, summary, p = self.view.legend, self.results_panel.summary, self.preferences

        def number(value: float) -> str:
            return f"{value:.2f}".replace(".", p.decimal_point())

        sf = summary.get("safety_factor")
        legend.value.setText("–" if not sf else number(sf["nominal"]))
        legend.range.setText(
            ""
            if not sf
            else self.tr("between {0} and {1}").format(number(sf["low"]), number(sf["high"]))
        )
        lines = []
        if "max_displacement_mm" in summary:
            lines.append(
                self.tr("Moves at most {0}").format(
                    p.format(summary["max_displacement_mm"], "length", 3)
                )
            )
        if "max_von_mises_mpa" in summary:
            lines.append(
                self.tr("Stress up to {0}").format(
                    p.format(summary["max_von_mises_mpa"], "stress", 3)
                )
            )
        legend.summary.setText("\n".join(lines))
        # The panel keeps the controls; the numbers are said once, here.
        self.results_panel.summary_label.setVisible(False)

    def _cut_at_height(self, percent: int) -> None:
        panel = self.results_panel
        panel.cut_axis.setCurrentIndex(2)
        panel.cut_position.setValue(percent)
        panel.cut_box.setChecked(percent < 100)

    def _cut_toggled(self, on: bool) -> None:
        if not on:
            slider = self.view.height_slider.slider
            slider.blockSignals(True)
            slider.setValue(100)
            slider.blockSignals(False)
            self.view.height_slider.set_range(
                self.view.height_slider.low, self.view.height_slider.high
            )

    # ----- supports and loads -----

    def new_condition(self, kind: str) -> None:
        """Open the dialog for a new support or load (on the faces already picked)."""
        if self.surface is None:
            return
        if self.showing_results:
            self.show_model()
        self.load_panel.tree.setCurrentItem(None)
        self.condition_dialog.start(kind)
        self._place_dialog()

    def edit_condition(self, item) -> None:
        """Open the dialog on ``item``, with its faces picked."""
        if self.surface is None:
            return
        if self.showing_results:
            self.show_model()
        self.face_seeds = [int(item.triangles[0])] if len(item.triangles) else []
        self.face_regions = [np.asarray(item.triangles)]
        self._selection_changed()
        self.condition_dialog.edit(item)
        self._place_dialog()

    def _place_dialog(self) -> None:
        dialog = getattr(self, "condition_dialog", None)
        if dialog is None or not dialog.active:
            return
        corner = self.view.mapToGlobal(self.view.rect().topRight())
        dialog.move(corner.x() - dialog.width() - 12, corner.y() + 44)
        dialog.raise_()

    def _condition_closed(self, _changed: bool) -> None:
        self.clear_selection()
        self._conditions_changed()

    def _draw_preview(self) -> None:
        self.view.clear_symbols("preview_")
        dialog = self.condition_dialog
        if dialog.active and self.surface is not None and dialog.kind == "bolt":
            hole = self.load_panel.hole_of(self.load_panel.selection)
            if hole is not None:
                self.view.draw_bolt("preview_symbol", hole, dialog.preview_vector())
        elif dialog.active and self.surface is not None:
            self.view.draw_symbol(
                "preview_symbol", dialog.kind, self.load_panel.selection, dialog.preview_vector()
            )

    def _conditions_changed(self) -> None:
        """Supports or loads changed: colours and symbols on the part."""
        self._refresh_marks()
        self._update_notices()
        if self.surface is None or self.showing_results:
            return
        self.view.clear_symbols()
        panel = self.load_panel
        for item in panel.active_items():
            vector = None
            if item.kind == "force":
                vector = np.array(item.value, dtype=float)
            elif item.kind == "pressure":
                vector = -float(item.value) * panel.faces_normal(item.triangles)
            elif item.kind == "bolt":
                hole = panel.hole_of(item.triangles)
                if hole is not None:
                    force = None if item.holds else np.array(item.value, dtype=float)
                    label = panel.describe(item)
                    self.view.draw_bolt(f"symbol_{item.uid}", hole, force, label, render=False)
                continue
            label = panel.describe(item) if not item.is_support else ""
            self.view.draw_symbol(
                f"symbol_{item.uid}", item.kind, item.triangles, vector, label, render=False
            )
        self._draw_preview()
        self.view.plotter.render()

    def pick_triangle(self, triangle: int, add: bool = False, flat: bool | None = None) -> None:
        """Select the face around ``triangle``; with ``add``, add or remove it. With
        ``flat`` (Alt+click in the view) only the part facing the same way as ``triangle``:
        a flat wall without the rounded corners around it. While the results are shown, a
        click probes the element instead."""
        if flat is None:  # a click in the view: was Alt held?
            flat, self.view.last_alt = self.view.last_alt, False
        if self.showing_results:
            self.results_panel.probe_picked(self.view.picked_dataset, triangle)
            return
        if self.surface is None:
            return
        if add:
            for i, region in enumerate(self.face_regions):
                if np.isin(triangle, region):
                    del self.face_regions[i], self.face_seeds[i]
                    self._selection_changed()
                    return
        else:
            self.face_seeds, self.face_regions = [], []
        self.face_seeds.append(triangle)
        if flat:
            region = self.surface.grow_flat(triangle, FLAT_ANGLE_DEG)
        else:
            region = self.surface.grow_face(triangle, FACE_ANGLE_DEG)
        self.face_regions.append(region)
        self._selection_changed()

    def clear_selection(self) -> None:
        self.face_seeds, self.face_regions = [], []
        self._selection_changed()

    def _selection_changed(self) -> None:
        triangles = (
            np.unique(np.concatenate(self.face_regions))
            if self.face_regions
            else np.zeros(0, dtype=np.int64)
        )
        area = self.surface.describe(triangles).area if triangles.size else 0.0
        self.load_panel.set_selection(triangles, area)
        self._refresh_marks()
        if self.condition_dialog.active:
            self.condition_dialog.refresh()
            self._draw_preview()

    def _refresh_marks(self) -> None:
        if self.surface is not None:
            highlight = None if self.condition_dialog.active else self.load_panel.current_item()
            self.view.set_marks(self.load_panel.marks(self.surface.n_triangles, highlight))

    def _about(self) -> None:
        QMessageBox.about(
            self,
            self.tr("About FEA3D"),
            self.tr("FEA3D: finite element analysis of FDM printed parts."),
        )

    def closeEvent(self, event) -> None:
        QApplication.instance().removeEventFilter(self.shortcut_guard)
        self.speed_dial.hide()
        self.condition_dialog.close()
        self.settings.setValue(LAYOUT_KEY, self.docks.saveState())
        self.settings.sync()
        self.view.plotter.close()
        super().closeEvent(event)
