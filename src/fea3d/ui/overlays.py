"""Controls drawn over the 3D view while the results are shown, as in the slicers'
preview: a legend in the top left corner with a list to choose what the colours show
and the main numbers, and a vertical slider on the right that cuts the part at a height
(like the layer slider: everything above it is hidden).
"""

from PySide6.QtCore import QEvent, Qt, Signal
from PySide6.QtWidgets import QComboBox, QFrame, QLabel, QSlider, QVBoxLayout, QWidget


class ResultsLegend(QFrame):
    """Top left: what the colours show, and the summary of the results."""

    def __init__(self, parent: QWidget):
        super().__init__(parent)
        self.setObjectName("legend")
        self.setAttribute(Qt.WidgetAttribute.WA_StyledBackground, True)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(14, 12, 14, 14)
        layout.setSpacing(2)
        # The answer first: the safety factor, big, with its range under it.
        self.value_caption = QLabel()
        self.value_caption.setObjectName("heroCaption")
        self.value = QLabel()
        self.value.setObjectName("heroValue")
        self.range = QLabel()
        self.range.setObjectName("legendSummary")
        self.summary = QLabel()
        self.summary.setObjectName("legendSummary")
        self.caption = QLabel()
        self.caption.setObjectName("heroCaption")
        self.field = QComboBox()
        self.field.setMinimumWidth(240)
        layout.addWidget(self.value_caption)
        layout.addWidget(self.value)
        layout.addWidget(self.range)
        layout.addSpacing(8)
        layout.addWidget(self.summary)
        layout.addSpacing(12)
        layout.addWidget(self.caption)
        layout.addSpacing(4)
        layout.addWidget(self.field)
        self.retranslate()
        self.hide()

    def retranslate(self) -> None:
        self.caption.setText(self.tr("Colour shows"))
        self.value_caption.setText(self.tr("Safety factor"))

    def changeEvent(self, event) -> None:
        if event.type() == QEvent.Type.LanguageChange:
            self.retranslate()
        super().changeEvent(event)

    def place(self) -> None:
        self.adjustSize()
        self.move(12, 12)
        self.raise_()


class HeightSlider(QFrame):
    """Right edge: cut the shown part at a height, from the bottom (0 %) to the top."""

    #: The height as a percentage of the part (100 shows everything).
    moved = Signal(int)

    def __init__(self, parent: QWidget):
        super().__init__(parent)
        self.setObjectName("heightSlider")
        self.setAttribute(Qt.WidgetAttribute.WA_StyledBackground, True)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(6, 8, 6, 8)
        layout.setSpacing(4)
        self.value_label = QLabel()
        self.value_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.value_label.setObjectName("legendSummary")
        self.slider = QSlider(Qt.Orientation.Vertical)
        self.slider.setRange(1, 100)
        self.slider.setValue(100)
        self.slider.valueChanged.connect(self._moved)
        layout.addWidget(self.value_label)
        layout.addWidget(self.slider, 1, Qt.AlignmentFlag.AlignHCenter)
        self.setFixedWidth(64)
        self.low = 0.0
        self.high = 1.0
        self.format = lambda z: f"{z:.1f}"
        self.retranslate()
        self.hide()

    def retranslate(self) -> None:
        self.slider.setToolTip(self.tr("Cut the part at a height to see inside"))
        self._show_value()

    def changeEvent(self, event) -> None:
        if event.type() == QEvent.Type.LanguageChange:
            self.retranslate()
        super().changeEvent(event)

    def set_range(self, low: float, high: float) -> None:
        self.low, self.high = low, high
        self._show_value()

    def cut_height(self) -> float:
        """The height of the cut, in mm."""
        return self.low + (self.high - self.low) * self.slider.value() / 100

    def _moved(self, value: int) -> None:
        self._show_value()
        self.moved.emit(value)

    def _show_value(self) -> None:
        self.value_label.setText(f"Z\n{self.format(self.cut_height())}")

    def place(self) -> None:
        parent = self.parentWidget()
        height = max(160, int(parent.height() * 0.6))
        self.setFixedHeight(height)
        self.move(parent.width() - self.width() - 12, (parent.height() - height) // 2)
        self.raise_()
