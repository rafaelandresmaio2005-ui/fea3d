"""Notices in the bottom right corner of the 3D view, as the slicers show them.

Each notice is a small card with a coloured mark (information, warning or error), its
text, an optional action link ("Add a support") and a close button. Notices have a key:
posting one with the same key replaces it, and :meth:`NotificationArea.keep` drops every
notice of a group that is no longer true (a support was added, say).
"""

from collections.abc import Callable
from dataclasses import dataclass

from PySide6.QtCore import QEvent, Qt, QTimer, Signal
from PySide6.QtWidgets import QFrame, QHBoxLayout, QLabel, QToolButton, QVBoxLayout, QWidget

from fea3d.ui.icons import icon

LEVEL_COLOURS = {"info": "#4f46e5", "warning": "#ff6f00", "error": "#d01b1b"}
LEVEL_ICONS = {"info": "info", "warning": "warning", "error": "warning"}


@dataclass
class Notice:
    key: str
    text: str
    level: str = "info"
    action: str = ""
    callback: Callable[[], None] | None = None


class NoticeCard(QFrame):
    closed = Signal(str)

    def __init__(self, notice: Notice, parent=None):
        super().__init__(parent)
        self.notice = notice
        self.setObjectName("notice")
        self.setProperty("level", notice.level)
        self.setAttribute(Qt.WidgetAttribute.WA_StyledBackground, True)
        layout = QHBoxLayout(self)
        layout.setContentsMargins(10, 8, 6, 8)
        layout.setSpacing(8)
        mark = QLabel()
        colour = LEVEL_COLOURS[notice.level]
        mark.setPixmap(icon(LEVEL_ICONS[notice.level], colour, size=16).pixmap(16, 16))
        mark.setAlignment(Qt.AlignmentFlag.AlignTop)
        layout.addWidget(mark)
        self.label = QLabel()
        self.label.setObjectName("noticeText")
        self.label.setWordWrap(True)
        self.label.setTextFormat(Qt.TextFormat.RichText)
        self.label.linkActivated.connect(self._act)
        layout.addWidget(self.label, 1)
        self.close_button = QToolButton()
        self.close_button.setAutoRaise(True)
        self.close_button.setIcon(icon("close", "#909090", size=12))
        self.close_button.clicked.connect(lambda: self.closed.emit(self.notice.key))
        layout.addWidget(self.close_button, 0, Qt.AlignmentFlag.AlignTop)
        self.refresh()

    def refresh(self) -> None:
        text = self.notice.text.replace("&", "&amp;").replace("<", "&lt;")
        if self.notice.action:
            colour = LEVEL_COLOURS["info"]
            text += (
                f'<br><a href="act" style="color:{colour}; text-decoration:none;">'
                f"{self.notice.action} ›</a>"
            )
        self.label.setText(text)

    def _act(self, _link: str) -> None:
        if self.notice.callback is not None:
            self.notice.callback()


class NotificationArea(QWidget):
    """The stack of notices, kept in the bottom right corner of its parent."""

    def __init__(self, parent: QWidget):
        super().__init__(parent)
        self.setObjectName("notifications")
        self.setAttribute(Qt.WidgetAttribute.WA_TranslucentBackground, True)
        self.layout_ = QVBoxLayout(self)
        self.layout_.setContentsMargins(0, 0, 0, 0)
        self.layout_.setSpacing(6)
        self.cards: dict[str, NoticeCard] = {}
        self.dismissed: set[str] = set()
        self.margin = 12
        parent.installEventFilter(self)
        self.hide()

    def notify(
        self,
        key: str,
        text: str,
        level: str = "info",
        action: str = "",
        callback: Callable[[], None] | None = None,
        timeout_ms: int = 0,
    ) -> NoticeCard | None:
        """Show (or update) a notice. One closed by the user stays closed until it
        stops being true (see :meth:`keep`)."""
        if key in self.dismissed:
            return None
        notice = Notice(key, text, level, action, callback)
        card = self.cards.get(key)
        if card is None:
            card = NoticeCard(notice, self)
            card.closed.connect(self.dismiss)
            self.cards[key] = card
            self.layout_.addWidget(card)
        else:
            card.notice = notice
            card.setProperty("level", level)
            card.style().unpolish(card)
            card.style().polish(card)
            card.refresh()
        if timeout_ms:
            QTimer.singleShot(timeout_ms, lambda: self.remove(key))
        self._place()
        return card

    def dismiss(self, key: str) -> None:
        self.dismissed.add(key)
        self.remove(key)

    def remove(self, key: str) -> None:
        card = self.cards.pop(key, None)
        if card is not None:
            card.hide()
            card.deleteLater()
        self._place()

    def keep(self, prefix: str, keys: set[str]) -> None:
        """Remove the notices starting with ``prefix`` whose key is not in ``keys``."""
        for key in [k for k in self.cards if k.startswith(prefix) and k not in keys]:
            self.remove(key)
        self.dismissed = {k for k in self.dismissed if not k.startswith(prefix) or k in keys}

    def clear(self) -> None:
        for key in list(self.cards):
            self.remove(key)

    def texts(self) -> list[str]:
        return [card.notice.text for card in self.cards.values()]

    def _place(self) -> None:
        if not self.cards:
            self.hide()
            return
        parent = self.parentWidget()
        width = min(360, max(240, parent.width() // 3))
        self.setFixedWidth(width)
        for card in self.cards.values():  # wrap the text clear of the mark and the close
            card.label.setFixedWidth(width - 70)
            card.label.setMinimumWidth(0)
        self.adjustSize()
        self.move(
            parent.width() - width - self.margin,
            parent.height() - self.sizeHint().height() - self.margin,
        )
        self.show()
        self.raise_()

    def eventFilter(self, watched, event) -> bool:
        if watched is self.parentWidget() and event.type() == QEvent.Type.Resize:
            self._place()
        return False
