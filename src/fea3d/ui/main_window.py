"""The main window: dockable panels around the 3D view, menus and preferences.

Panels (QtAds): the 3D view in the centre, Project (the objects of the open 3MF) and
Properties on the left, Log at the bottom. They can be moved, stacked, floated and
closed; the arrangement is kept between sessions. Every text goes through ``tr`` and
changes as soon as the language does.
"""

from pathlib import Path

import numpy as np
import PySide6QtAds as QtAds
import pyvista as pv
from PySide6.QtCore import QByteArray, QEvent, QSettings, Qt, Signal
from PySide6.QtGui import QAction, QKeySequence
from PySide6.QtWidgets import (
    QApplication,
    QComboBox,
    QDialog,
    QDialogButtonBox,
    QFileDialog,
    QFormLayout,
    QLabel,
    QMainWindow,
    QMessageBox,
    QPlainTextEdit,
    QTreeWidget,
    QTreeWidgetItem,
    QVBoxLayout,
    QWidget,
)
from pyvistaqt import QtInteractor

from fea3d.ui.i18n import install_language
from fea3d.ui.preferences import (
    DECIMALS,
    LANGUAGES,
    THEMES,
    UNIT_CHOICES,
    Preferences,
    load_preferences,
    save_preferences,
)
from fea3d.ui.theme import VIEW_BACKGROUND, apply_theme

PART_COLOR = "#c8ccd2"


class View3D(QWidget):
    """The 3D view of the part."""

    def __init__(self, parent=None):
        super().__init__(parent)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        self.plotter = QtInteractor(self)
        self.plotter.add_axes()
        layout.addWidget(self.plotter.interactor)
        self.mesh: pv.PolyData | None = None

    def set_theme(self, theme: str) -> None:
        bottom, top = VIEW_BACKGROUND[theme]
        self.plotter.set_background(bottom, top=top)

    def show_surface(self, vertices: np.ndarray, faces: np.ndarray) -> pv.PolyData:
        self.plotter.clear_actors()
        self.mesh = pv.PolyData.from_regular_faces(np.asarray(vertices), np.asarray(faces))
        self.plotter.add_mesh(self.mesh, color=PART_COLOR, smooth_shading=False, name="part")
        self.plotter.reset_camera()
        return self.mesh


class PreferencesDialog(QDialog):
    def __init__(self, preferences: Preferences, parent=None):
        super().__init__(parent)
        self.setWindowTitle(self.tr("Preferences"))
        form = QFormLayout(self)
        self.language = self._combo(LANGUAGES, preferences.language, translate=True)
        self.theme = self._combo({t: t for t in THEMES}, preferences.theme, translate=True)
        self.decimal = self._combo(DECIMALS, preferences.decimal, translate=True)
        form.addRow(self.tr("Language"), self.language)
        form.addRow(self.tr("Theme"), self.theme)
        form.addRow(self.tr("Decimal separator"), self.decimal)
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
        buttons = QDialogButtonBox(
            QDialogButtonBox.StandardButton.Ok | QDialogButtonBox.StandardButton.Cancel
        )
        buttons.accepted.connect(self.accept)
        buttons.rejected.connect(self.reject)
        form.addRow(buttons)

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
        )


class MainWindow(QMainWindow):
    #: Emitted with the path of a project that was opened.
    project_opened = Signal(str)

    def __init__(self, settings: QSettings | None = None):
        super().__init__()
        self.settings = settings or QSettings()
        self.preferences = load_preferences(self.settings)
        self.model = None  # the open 3MF (Model3MF)
        self.resize(1400, 900)

        QtAds.CDockManager.setConfigFlag(QtAds.CDockManager.eConfigFlag.OpaqueSplitterResize, True)
        self.docks = QtAds.CDockManager(self)
        self.view = View3D()
        self.view_dock = self._dock("view", self.view)
        central = self.docks.setCentralWidget(self.view_dock)
        self.project_tree = QTreeWidget()
        self.project_tree.setHeaderHidden(True)
        self.project_tree.itemSelectionChanged.connect(self._object_selected)
        self.project_dock = self._dock("project", self.project_tree)
        left = self.docks.addDockWidget(
            QtAds.DockWidgetArea.LeftDockWidgetArea, self.project_dock, central
        )
        self.properties = QWidget()
        QVBoxLayout(self.properties).addWidget(QLabel())
        self.properties_dock = self._dock("properties", self.properties)
        self.docks.addDockWidget(
            QtAds.DockWidgetArea.BottomDockWidgetArea, self.properties_dock, left
        )
        self.log = QPlainTextEdit()
        self.log.setReadOnly(True)
        self.log_dock = self._dock("log", self.log)
        self.docks.addDockWidget(QtAds.DockWidgetArea.BottomDockWidgetArea, self.log_dock, central)
        self._build_menus()
        self.apply_preferences(self.preferences, save=False)
        state = self.settings.value("layout")
        if isinstance(state, QByteArray) and not state.isEmpty():
            self.docks.restoreState(state)
        self.statusBar()
        self.retranslate()

    def _dock(self, name: str, widget: QWidget) -> QtAds.CDockWidget:
        dock = QtAds.CDockWidget(self.docks, name)
        dock.setObjectName(name)
        dock.setWidget(widget)
        dock.setFeature(QtAds.CDockWidget.DockWidgetFeature.DockWidgetClosable, name != "view")
        return dock

    def _build_menus(self) -> None:
        bar = self.menuBar()
        self.file_menu = bar.addMenu("")
        self.open_action = QAction(self)
        self.open_action.setShortcut(QKeySequence.StandardKey.Open)
        self.open_action.triggered.connect(self._ask_open)
        self.quit_action = QAction(self)
        self.quit_action.setShortcut(QKeySequence.StandardKey.Quit)
        self.quit_action.setMenuRole(QAction.MenuRole.QuitRole)
        self.quit_action.triggered.connect(self.close)
        self.file_menu.addActions([self.open_action, self.quit_action])
        self.edit_menu = bar.addMenu("")
        self.preferences_action = QAction(self)
        self.preferences_action.setShortcut(QKeySequence.StandardKey.Preferences)
        self.preferences_action.setMenuRole(QAction.MenuRole.PreferencesRole)
        self.preferences_action.triggered.connect(self.edit_preferences)
        self.edit_menu.addAction(self.preferences_action)
        self.view_menu = bar.addMenu("")
        for dock in (self.project_dock, self.properties_dock, self.log_dock):
            self.view_menu.addAction(dock.toggleViewAction())
        self.help_menu = bar.addMenu("")
        self.about_action = QAction(self)
        self.about_action.setMenuRole(QAction.MenuRole.AboutRole)
        self.about_action.triggered.connect(self._about)
        self.help_menu.addAction(self.about_action)

    def retranslate(self) -> None:
        self.setWindowTitle(self.tr("FEA3D"))
        self.view_dock.setWindowTitle(self.tr("3D view"))
        self.project_dock.setWindowTitle(self.tr("Project"))
        self.properties_dock.setWindowTitle(self.tr("Properties"))
        self.log_dock.setWindowTitle(self.tr("Log"))
        self.file_menu.setTitle(self.tr("&File"))
        self.open_action.setText(self.tr("Open 3MF…"))
        self.quit_action.setText(self.tr("Quit"))
        self.edit_menu.setTitle(self.tr("&Edit"))
        self.preferences_action.setText(self.tr("Preferences…"))
        self.view_menu.setTitle(self.tr("&View"))
        self.help_menu.setTitle(self.tr("&Help"))
        self.about_action.setText(self.tr("About FEA3D"))
        if self.model is None:
            self.statusBar().showMessage(self.tr("Open a 3MF project to start."))

    def changeEvent(self, event) -> None:
        if event.type() == QEvent.Type.LanguageChange:
            self.retranslate()
        super().changeEvent(event)

    def apply_preferences(self, preferences: Preferences, save: bool = True) -> None:
        self.preferences = preferences
        app = QApplication.instance()
        apply_theme(app, preferences.theme)
        self.view.set_theme(preferences.theme)
        install_language(preferences.language_code())
        if save:
            save_preferences(preferences, self.settings)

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
        for warning in self.model.warnings:
            self.message(warning)
        self.message(self.tr("Opened {0}").format(Path(path).name))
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
        if obj is not None:
            mesh = obj.mesh()
            self.view.show_surface(mesh.vertices, mesh.faces)

    def _about(self) -> None:
        QMessageBox.about(
            self,
            self.tr("About FEA3D"),
            self.tr("FEA3D: finite element analysis of FDM printed parts."),
        )

    def closeEvent(self, event) -> None:
        self.settings.setValue("layout", self.docks.saveState())
        self.settings.sync()
        self.view.plotter.close()
        super().closeEvent(event)
