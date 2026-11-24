"""A guided tour of the app that moves on by itself as the user does each step.

A card floats over the window with what to do next, and an orange frame marks where to
do it. Every 300 ms the tour checks the window's state (a project is open, faces are
selected, a support exists, the results are shown...) and goes to the next step as soon
as the current one is done; "Next" skips a step, "Close" ends the tour. It starts by
itself the first time the app opens and again from Help > Tutorial.
"""

from collections.abc import Callable
from dataclasses import dataclass

from PySide6.QtCore import QEvent, QSettings, Qt, QTimer
from PySide6.QtWidgets import (
    QFrame,
    QHBoxLayout,
    QLabel,
    QPushButton,
    QVBoxLayout,
    QWidget,
)

HIGHLIGHT = "#ff6f00"  # the slicers' orange, for what to do next
SETTINGS_KEY = "tutorial/done"


@dataclass
class Step:
    key: str
    target: Callable[[], QWidget | None]
    done: Callable[[], bool]


class Tutorial(QFrame):
    def __init__(self, window, settings: QSettings):
        super().__init__(window)
        self.window = window
        self.settings = settings
        self.index = 0
        self.active = False
        self.setObjectName("tutorial")
        self.setFrameShape(QFrame.Shape.StyledPanel)
        self.setStyleSheet(
            f"#tutorial {{ background: palette(window); border: 2px solid {HIGHLIGHT};"
            " border-radius: 10px; }"
        )
        self.setAttribute(Qt.WidgetAttribute.WA_StyledBackground)
        self.setFixedWidth(360)
        layout = QVBoxLayout(self)
        self.counter = QLabel()
        self.title = QLabel()
        font = self.title.font()
        font.setBold(True)
        font.setPointSizeF(font.pointSizeF() * 1.15)
        self.title.setFont(font)
        self.text = QLabel()
        self.text.setWordWrap(True)
        self.text.setTextFormat(Qt.TextFormat.RichText)
        layout.addWidget(self.counter)
        layout.addWidget(self.title)
        layout.addWidget(self.text)
        buttons = QHBoxLayout()
        self.close_button = QPushButton()
        self.close_button.clicked.connect(self.finish)
        self.next_button = QPushButton()
        self.next_button.setObjectName("primary")
        self.next_button.clicked.connect(self.next)
        buttons.addWidget(self.close_button)
        buttons.addStretch()
        buttons.addWidget(self.next_button)
        layout.addLayout(buttons)

        self.frame = QFrame(window)
        self.frame.setStyleSheet(f"border: 3px solid {HIGHLIGHT}; border-radius: 6px;")
        self.frame.setAttribute(Qt.WidgetAttribute.WA_TransparentForMouseEvents)
        self.frame.hide()
        self._camera = None
        self._field = None
        self.steps = self._steps()
        self.timer = QTimer(self)
        self.timer.setInterval(300)
        self.timer.timeout.connect(self.check)
        self.hide()

    # ----- the steps -----

    def _steps(self) -> list[Step]:
        w = self.window
        panel = w.load_panel
        results = w.results_panel

        def has(kinds: tuple[str, ...]) -> bool:
            return any(item.kind in kinds for item in panel.items)

        def camera_moved() -> bool:
            position = w.view.plotter.camera_position
            if self._camera is None:
                self._camera = position
                return False
            return position != self._camera

        def map_changed() -> bool:
            if self._field is None:
                self._field = results.field.currentIndex()
            return (
                results.field.currentIndex() != self._field
                or results.probe is not None
                or results.cut_box.isChecked()
                or results.threshold_box.isChecked()
            )

        return [
            Step("welcome", lambda: None, lambda: False),
            Step(
                "open",
                lambda: w.home.open_button if w.showing_home else w.project_tree,
                lambda: w.model is not None,
            ),
            Step("object", lambda: w.project_tree, lambda: w.surface is not None),
            Step("rotate", lambda: w.view, camera_moved),
            Step(
                "select_support",
                lambda: w.view,
                lambda: panel.selection.size > 0 or has(("fixed", "sliding")),
            ),
            Step("support", lambda: w.supports_button, lambda: has(("fixed", "sliding"))),
            Step(
                "select_load",
                lambda: w.view,
                lambda: has(("force", "pressure")) or self._new_selection(),
            ),
            Step("load", lambda: w.loads_button, lambda: has(("force", "pressure"))),
            Step("calculate", lambda: panel.run_button, lambda: panel.job is not None),
            Step("wait", lambda: panel.progress, lambda: w.showing_results),
            Step("explore", lambda: results.field, map_changed),
            Step("compare", lambda: panel.compare_button, lambda: w.comparison_dialog is not None),
            Step("done", lambda: None, lambda: False),
        ]

    def _new_selection(self) -> bool:
        """Faces selected that are not already a support."""
        panel = self.window.load_panel
        if panel.selection.size == 0:
            return False
        import numpy as np

        used = [item.triangles for item in panel.items]
        return not any(np.array_equal(panel.selection, t) for t in used)

    def texts(self) -> dict[str, tuple[str, str]]:
        return {
            "welcome": (
                self.tr("Welcome to FEA3D"),
                self.tr(
                    "This tour shows how to analyse a printed part, one step at a time. "
                    "It moves on by itself when you do each step.<br><br>"
                    "Press <b>Next</b> to start."
                ),
            ),
            "open": (
                self.tr("1. Open a project"),
                self.tr(
                    "Open a 3MF project saved by Bambu Studio or Orca Slicer: "
                    "<b>File › Open 3MF…</b> (⌘O)."
                ),
            ),
            "object": (
                self.tr("2. Choose the part"),
                self.tr("Click the part to analyse in the <b>Project</b> list."),
            ),
            "rotate": (
                self.tr("3. Look around"),
                self.tr(
                    "In the 3D view, <b>drag</b> to turn the part and <b>scroll</b> to zoom. "
                    "Turn it a little."
                ),
            ),
            "select_support": (
                self.tr("4. Pick where it is held"),
                self.tr(
                    "<b>Click a face</b> of the part where it is fixed (for example the "
                    "bottom). Shift+click adds more faces. Selected faces turn orange."
                ),
            ),
            "support": (
                self.tr("5. Hold it there"),
                self.tr(
                    "Press <b>Supports › Fixed</b> in the top bar. The faces you picked are "
                    "in the dialog (click more if you want); press <b>OK</b>. They turn blue, "
                    "with cones, and will not move. (<i>Sliding</i> only stops them moving "
                    "through the surface.)"
                ),
            ),
            "select_load": (
                self.tr("6. Pick where the force acts"),
                self.tr("<b>Click the face</b> (or faces, with Shift) that is pushed or pulled."),
            ),
            "load": (
                self.tr("7. Apply the force"),
                self.tr(
                    "Press <b>Loads › Force</b>. Choose the direction: <b>normal to the "
                    "faces</b> pushes into them, <b>x, y, z</b> any other (for example "
                    "<b>−20</b> in z pushes down). Type the value and press <b>OK</b>: red "
                    "arrows show it."
                ),
            ),
            "calculate": (
                self.tr("8. Calculate"),
                self.tr(
                    "Choose the material and the element size in the <b>Study</b> panel if "
                    "you want, then press <b>Calculate</b> at the top right."
                ),
            ),
            "wait": (
                self.tr("9. Calculating…"),
                self.tr(
                    "The part is split into walls, top/bottom and infill, meshed and "
                    "solved. It takes from seconds to a minute or two. You can cancel."
                ),
            ),
            "explore": (
                self.tr("10. Read the results"),
                self.tr(
                    "Red is weak. Try another <b>map</b> (displacement, σ33 between "
                    "layers…), a <b>cut</b>, a <b>threshold</b>, or click the part to "
                    "read its values. The critical points are listed below."
                ),
            ),
            "compare": (
                self.tr("11. Try other orientations"),
                self.tr(
                    "Go back to <b>Prepare</b> and press <b>Compare 6 orientations</b> in "
                    "the Study panel: the same analysis with each face of the part on the "
                    "bed. It takes a few minutes."
                ),
            ),
            "done": (
                self.tr("That's it"),
                self.tr(
                    "Double-click an orientation in the table to see its maps. "
                    "The tour is in <b>Help › Tutorial</b> whenever you want it again."
                ),
            ),
        }

    # ----- running -----

    def start(self) -> None:
        self.active = True
        self.index = 0
        self._camera = None
        self._field = None
        self.show()
        self.raise_()
        self.timer.start()
        self.show_step()

    def show_step(self) -> None:
        step = self.steps[self.index]
        title, text = self.texts()[step.key]
        self.counter.setText(self.tr("Step {0} of {1}").format(self.index + 1, len(self.steps)))
        self.title.setText(title)
        self.text.setText(text)
        last = self.index == len(self.steps) - 1
        self.next_button.setText(self.tr("Finish") if last else self.tr("Next"))
        self.close_button.setText(self.tr("Close tutorial"))
        self.close_button.setVisible(not last)
        self.adjustSize()
        self.place()

    def place(self) -> None:
        """Card at the top right of the 3D view; frame around the step's target."""
        view = self.window.view
        if view.isVisible():
            corner = view.mapTo(self.window, view.rect().topRight())
            self.move(max(0, corner.x() - self.width() - 16), corner.y() + 16)
        else:
            self.move(self.window.width() - self.width() - 24, 60)
        self.raise_()
        target = self.steps[self.index].target()
        if target is None or not target.isVisible():
            self.frame.hide()
            return
        top_left = target.mapTo(self.window, target.rect().topLeft())
        self.frame.setGeometry(
            top_left.x() - 3, top_left.y() - 3, target.width() + 6, target.height() + 6
        )
        self.frame.show()
        self.frame.raise_()
        self.raise_()

    def check(self) -> None:
        """Move on while the current step is done (several at once when they already are)."""
        if not self.active:
            return
        moved = False
        while self.index < len(self.steps) - 1 and self.steps[self.index].done():
            self.index += 1
            moved = True
        if moved:
            self.show_step()
        else:
            self.place()

    def next(self) -> None:
        if self.index >= len(self.steps) - 1:
            self.finish()
            return
        self.index += 1
        self.show_step()

    def finish(self) -> None:
        self.active = False
        self.timer.stop()
        self.hide()
        self.frame.hide()
        self.settings.setValue(SETTINGS_KEY, True)
        self.settings.sync()

    @property
    def step(self) -> str:
        return self.steps[self.index].key

    def changeEvent(self, event) -> None:
        if event.type() == QEvent.Type.LanguageChange and self.active:
            self.show_step()
        super().changeEvent(event)
