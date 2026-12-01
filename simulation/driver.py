"""Ver e mexer na app como uma pessoa: árvore de acessibilidade, captura de ecrã e
eventos reais de rato e teclado (QTest), dentro do processo da app.

Coordenadas: as do "quadro", a imagem que o agente vê, em pixels lógicos a partir do
canto superior esquerdo da área da janela principal (sem a barra de título). Diálogos e
menus que saiam da janela alargam o quadro.
"""

from __future__ import annotations

import contextlib
from dataclasses import dataclass

from PySide6.QtCore import QEvent, QObject, QPoint, QPointF, QRect, Qt
from PySide6.QtGui import (
    QAccessible,
    QColor,
    QFont,
    QImage,
    QKeySequence,
    QPainter,
    QPen,
    QWheelEvent,
    QWindow,
)
from PySide6.QtTest import QTest
from PySide6.QtWidgets import QApplication, QWidget

#: Papéis que se mostram ao agente (os outros só servem de caminho na árvore).
SHOWN_ROLES = {
    "Button", "PushButton", "CheckBox", "RadioButton", "ButtonMenu", "ButtonDropDown",
    "ComboBox", "EditableText", "SpinBox", "Slider", "Dial", "MenuItem", "PageTab",
    "ListItem", "TreeItem", "Link", "Cell", "ProgressBar", "StaticText", "Dialog",
    "AlertMessage", "Heading", "Row",
}  # fmt: skip
#: Papéis em que se clica ou escreve: sem nome acessível, são uma falha de acessibilidade.
INTERACTIVE_ROLES = SHOWN_ROLES - {"StaticText", "ProgressBar", "Dialog", "Heading", "Row"}
MAX_ELEMENTS = 220
MAX_TEXT = 160

MODIFIERS = {
    "shift": Qt.KeyboardModifier.ShiftModifier,
    "alt": Qt.KeyboardModifier.AltModifier,
    "option": Qt.KeyboardModifier.AltModifier,
    "cmd": Qt.KeyboardModifier.ControlModifier,  # no Mac o Qt chama Control ao ⌘
    "ctrl": Qt.KeyboardModifier.MetaModifier,
}


@dataclass
class Element:
    id: int
    role: str
    name: str
    value: str
    description: str
    states: list[str]
    rect: QRect  # global, lógico
    window: str
    widget_class: str

    def line(self, origin: QPoint) -> str:
        r = self.rect.translated(-origin)
        name = self.name or "(sem nome acessível)"
        parts = [f"[{self.id}] {self.role} «{name}»"]
        if self.value and self.value != self.name:
            parts.append(f"valor «{self.value}»")
        if self.description and self.description != self.name:
            parts.append(f"dica «{self.description}»")
        if self.states:
            parts.append("(" + ", ".join(self.states) + ")")
        parts.append(f"@({r.x()},{r.y()} {r.width()}×{r.height()})")
        return " ".join(parts)


@dataclass
class Observation:
    elements: list[Element]
    origin: QPoint  # canto do quadro, em coordenadas globais
    clean: QImage
    marked: QImage
    view_rect: QRect | None  # vista 3D, coordenadas do quadro
    windows: list[str]
    unnamed: list[dict]

    def text(self) -> str:
        lines = [f"Janelas abertas: {', '.join(self.windows)}"]
        if self.view_rect is not None:
            v = self.view_rect
            lines.append(
                f"[V] Vista 3D da peça @({v.x()},{v.y()} {v.width()}×{v.height()}): "
                "não tem elementos; clica nela com coordenadas x,y do quadro (grelha de 100 px)."
            )
        lines += [e.line(self.origin) for e in self.elements]
        return "\n".join(lines)


def _text(iface, kind) -> str:
    try:
        value = iface.text(kind) or ""
    except RuntimeError:
        return ""
    value = " ".join(value.split())
    return value[:MAX_TEXT] + ("…" if len(value) > MAX_TEXT else "")


def _forget(iface) -> None:
    """Larga o invólucro Python de uma interface de acessibilidade. As interfaces não são
    QObject: quando o Qt as apaga (um menu ou lista que fecha), o PySide não sabe, e um
    widget novo criado no mesmo endereço passava a vir como "already deleted"."""
    from shiboken6 import invalidate

    with contextlib.suppress(RuntimeError, TypeError):
        invalidate(iface)


def _object_info(iface) -> tuple[str, str]:
    """Classe e objectName do widget por trás de uma interface. O invólucro Python criado
    aqui é largado logo a seguir: se ficasse no mapa do PySide depois de o Qt apagar o
    objeto, um objeto novo no mesmo endereço vinha como "já apagado" (por exemplo nos
    filtros de eventos da app)."""
    obj = iface.object()
    if obj is None:
        return "", ""
    try:
        info = (obj.metaObject().className(), obj.objectName())
    except RuntimeError:
        return "", ""
    return info


def _states(state) -> list[str]:
    names = {
        "disabled": "desativado", "checked": "marcado", "focused": "com foco",
        "selected": "selecionado", "expanded": "aberto", "collapsed": "fechado",
        "readOnly": "só leitura", "pressed": "premido", "modal": "modal",
    }  # fmt: skip
    return [label for attr, label in names.items() if getattr(state, attr, False)]


def fresh(obj, cls):
    """Um invólucro Python válido para um objeto que o Qt acabou de devolver.

    O PySide guarda os invólucros por endereço. Quando o C++ apaga um objeto sem o PySide
    saber (menus e listas de combos que fecham, por exemplo), o invólucro fica no mapa
    marcado como apagado, e um objeto novo no mesmo endereço passa a vir com esse
    invólucro morto ("already deleted"). Como o objeto acabou de ser devolvido pelo Qt, o
    endereço é de um objeto vivo: cria-se um invólucro novo para ele."""
    from shiboken6 import getCppPointer, isValid, wrapInstance

    if obj is None or isValid(obj):
        return obj
    new = wrapInstance(getCppPointer(obj)[0], cls)
    if not isValid(new):
        raise RuntimeError(f"não foi possível obter um invólucro válido para {cls.__name__}")
    return new


class KeepActive(QObject):
    """Engole a notícia de que a app deixou de ser a ativa. A app da simulação corre por
    trás de outra (o terminal ou o Claude), e o macOS desativa-a depois de cada clique;
    o Qt fechava então os menus e listas abertos, coisa que a uma pessoa não acontece."""

    def eventFilter(self, watched, event) -> bool:
        return event.type() in (
            QEvent.Type.ApplicationStateChange,
            QEvent.Type.ApplicationDeactivate,
        )


def activate_app() -> None:
    """Torna a app a ativa no macOS (como quando se clica no ícone). Sem isto, lançada por
    trás de um terminal, o macOS reativa a outra app e o Qt fecha os menus abertos."""
    if QApplication.applicationState() == Qt.ApplicationState.ApplicationActive:
        return
    try:
        from AppKit import (
            NSApplication,
            NSApplicationActivateIgnoringOtherApps,
            NSRunningApplication,
        )
    except ImportError:  # sem PyObjC: fica como está
        return
    NSRunningApplication.currentApplication().activateWithOptions_(
        NSApplicationActivateIgnoringOtherApps
    )
    NSApplication.sharedApplication().activateIgnoringOtherApps_(True)


def retry(function, target, *args):
    """Chama ``function(target, ...)``; se o PySide disser que o invólucro de ``target`` está
    "já apagado" (ver :func:`fresh`), volta a embrulhar o mesmo endereço e tenta outra vez."""
    from shiboken6 import getCppPointer, wrapInstance

    try:
        return function(target, *args)
    except RuntimeError as error:
        if "already deleted" not in str(error):
            raise
        cls = QWindow if isinstance(target, QWindow) else QWidget
        return function(wrapInstance(getCppPointer(target)[0], cls), *args)


class Driver:
    def __init__(self, window, keyboard_only: bool = False):
        self.window = window
        self.keyboard_only = keyboard_only
        self.last: Observation | None = None
        self.unnamed_seen: dict[str, dict] = {}
        self.keep_active = KeepActive()
        QApplication.instance().installEventFilter(self.keep_active)

    # ----- ver -----

    def _windows(self) -> list[QWidget]:
        main = self.window
        others = [
            fresh(w, QWidget)
            for w in QApplication.topLevelWidgets()
            if w is not main and w.isVisible() and w.isWindow() and w.width() > 2
            and w.height() > 2 and w.windowType() != Qt.WindowType.ToolTip
        ]  # fmt: skip
        return [main, *others]

    def _client_rect(self, w: QWidget) -> QRect:
        return QRect(w.mapToGlobal(QPoint(0, 0)), w.size())

    def observe(self) -> Observation:
        windows = self._windows()
        rects = [self._client_rect(w) for w in windows]
        canvas = QRect(rects[0])
        for r in rects[1:]:
            canvas = canvas.united(r)
        origin = canvas.topLeft()
        elements: list[Element] = []
        unnamed: list[dict] = []
        for w, r in zip(windows, rects, strict=True):
            title = w.windowTitle() or type(w).__name__
            iface = QAccessible.queryAccessibleInterface(w)
            if iface is not None:
                self._walk(iface, r, title, elements, unnamed, depth=0)
        # O que está tapado por um diálogo ou menu aberto por cima não se mostra.
        covers = [(windows.index(w), r) for w, r in zip(windows, rects, strict=True)][1:]
        titles = [w.windowTitle() or type(w).__name__ for w in windows]
        elements = [
            e
            for e in elements
            if not any(
                i > titles.index(e.window) and r.contains(e.rect.center()) for i, r in covers
            )
        ]
        for k, e in enumerate(elements, 1):
            e.id = k
        view_rect = None
        plotter = getattr(getattr(self.window, "view", None), "plotter", None)
        if plotter is not None and plotter.interactor.isVisible():
            widget = plotter.interactor
            view_rect = QRect(widget.mapToGlobal(QPoint(0, 0)) - origin, widget.size())
        clean = self._compose(windows, rects, canvas)
        marked = self._marks(clean, elements, origin, view_rect)
        for item in unnamed:
            self.unnamed_seen.setdefault(f"{item['janela']}|{item['classe']}|{item['dica']}", item)
        self.last = Observation(
            elements,
            origin,
            clean,
            marked,
            view_rect,
            [w.windowTitle() or type(w).__name__ for w in windows],
            unnamed,
        )
        return self.last

    def _walk(self, iface, clip: QRect, title, elements, unnamed, depth) -> None:
        if depth > 40 or len(elements) >= MAX_ELEMENTS:
            return
        try:
            state = iface.state()
            role = iface.role().name
            rect = iface.rect()
        except RuntimeError:
            return
        if state.invisible or state.offscreen:
            return
        visible = rect.width() > 0 and rect.height() > 0 and rect.intersects(clip)
        if visible and role in SHOWN_ROLES:
            name = _text(iface, QAccessible.Text.Name)
            value = _text(iface, QAccessible.Text.Value)
            description = _text(iface, QAccessible.Text.Description)
            cls, object_name = "", ""
            if role in INTERACTIVE_ROLES and not name:  # só para o relatório de acessibilidade
                cls, object_name = _object_info(iface)
            if role != "StaticText" or name:
                element = Element(
                    len(elements) + 1, role, name, value, description, _states(state),
                    rect.intersected(clip), title, cls,
                )  # fmt: skip
                elements.append(element)
                if role in INTERACTIVE_ROLES and not name:
                    unnamed.append(
                        {"janela": title, "papel": role, "classe": cls, "dica": description,
                         "objeto": object_name}
                    )  # fmt: skip
        for k in range(iface.childCount()):
            child = iface.child(k)
            if child is not None:
                self._walk(child, clip, title, elements, unnamed, depth + 1)

    def _compose(self, windows, rects, canvas: QRect) -> QImage:
        image = QImage(canvas.size(), QImage.Format.Format_RGB32)
        image.fill(QColor(40, 40, 46))
        painter = QPainter(image)
        painter.setRenderHint(QPainter.RenderHint.SmoothPixmapTransform)
        for w, r in zip(windows, rects, strict=True):
            pixmap = w.grab()
            painter.drawPixmap(QRect(r.topLeft() - canvas.topLeft(), r.size()), pixmap)
        painter.end()
        return image

    def _marks(self, clean: QImage, elements, origin: QPoint, view_rect) -> QImage:
        image = clean.copy()
        painter = QPainter(image)
        font = QFont()
        font.setPixelSize(10)
        font.setBold(True)
        painter.setFont(font)
        if view_rect is not None:  # grelha de coordenadas na vista 3D
            painter.setPen(QPen(QColor(255, 255, 255, 60), 1))
            x0 = (view_rect.left() // 100 + 1) * 100
            for x in range(x0, view_rect.right(), 100):
                painter.drawLine(x, view_rect.top(), x, view_rect.bottom())
                painter.drawText(x + 2, view_rect.top() + 12, str(x))
            y0 = (view_rect.top() // 100 + 1) * 100
            for y in range(y0, view_rect.bottom(), 100):
                painter.drawLine(view_rect.left(), y, view_rect.right(), y)
                painter.drawText(view_rect.left() + 2, y - 2, str(y))
        for e in elements:
            if e.role in ("StaticText", "Row", "Dialog", "Heading"):
                continue
            r = e.rect.translated(-origin)
            painter.setPen(QPen(QColor(255, 196, 0, 170), 1))
            painter.drawRect(r)
            label = str(e.id)
            box = QRect(r.left(), r.top(), 6 + 6 * len(label), 12)
            painter.fillRect(box, QColor(255, 196, 0))
            painter.setPen(QColor(0, 0, 0))
            painter.drawText(box, Qt.AlignmentFlag.AlignCenter, label)
        painter.end()
        return image

    # ----- mexer -----

    def _point(self, element: int | None, x, y) -> QPoint:
        if element is not None:
            for e in self.last.elements if self.last else []:
                if e.id == element:
                    return e.rect.center()
            raise ValueError(f"Não há elemento {element} no ecrã atual")
        if x is None or y is None:
            raise ValueError("Falta o alvo: um elemento ou as coordenadas x, y")
        return self.last.origin + QPoint(int(x), int(y))

    def _window_at(self, global_point: QPoint):
        """(widget, ponto local) para um evento de rato nesse ponto: o widget por baixo do
        ponto na janela da frente que o contém, procurando das janelas da frente para trás.
        Evita o widgetAt do Qt, que falha em janelas de ferramenta e quando a app não está
        ativa no macOS."""
        for window in reversed(self._windows()):
            if not self._client_rect(window).contains(global_point):
                continue
            local = window.mapFromGlobal(global_point)
            # Invólucros mortos do PySide: ver fresh() e retry().
            child = fresh(window.childAt(local), QWidget) or window
            return child, child.mapFromGlobal(global_point)
        raise ValueError("Não há nada da app nesse ponto")

    @staticmethod
    def _modifiers(text: str | None):
        result = Qt.KeyboardModifier.NoModifier
        for part in (text or "").lower().replace("+", " ").split():
            if part in MODIFIERS:
                result |= MODIFIERS[part]
        return result

    def describe(self, element, x, y) -> str:
        if element is not None and self.last:
            for e in self.last.elements:
                if e.id == element:
                    return f"[{e.id}] {e.role} «{e.name or e.description or e.widget_class}»"
        return f"({x},{y})"

    def click(self, element=None, x=None, y=None, modifiers=None, button="left", double=False):
        point = self._point(element, x, y)
        target, local = self._window_at(point)
        mods = self._modifiers(modifiers)
        qt_button = Qt.MouseButton.RightButton if button == "right" else Qt.MouseButton.LeftButton
        action = QTest.mouseDClick if double else QTest.mouseClick
        retry(action, target, qt_button, mods, local)

    def _activate(self) -> None:
        """Põe a app à frente, como quando uma pessoa clica nela. No macOS, com a app por
        trás de outra (o terminal que a lançou), os menus fecham-se logo ao abrir."""
        activate_app()
        window = self.window
        if not window.isActiveWindow():
            window.raise_()
            window.activateWindow()

    def hover(self, element=None, x=None, y=None):
        target, local = self._window_at(self._point(element, x, y))
        retry(QTest.mouseMove, target, local)

    def drag(self, x, y, x2, y2, modifiers=None):
        start = self.last.origin + QPoint(int(x), int(y))
        end = self.last.origin + QPoint(int(x2), int(y2))
        target, local = self._window_at(start)
        offset = local - start  # do global para o local da janela de partida
        mods = self._modifiers(modifiers)
        retry(QTest.mousePress, target, Qt.MouseButton.LeftButton, mods, local)
        steps = 12
        for k in range(1, steps + 1):
            retry(QTest.mouseMove, target, start + (end - start) * (k / steps) + offset, 10)
        retry(QTest.mouseRelease, target, Qt.MouseButton.LeftButton, mods, end + offset)

    def scroll(self, element=None, x=None, y=None, amount: int = 1):
        point = self._point(element, x, y)
        target, local = self._window_at(point)
        event = QWheelEvent(
            QPointF(local), QPointF(point), QPoint(0, 0), QPoint(0, -120 * int(amount)),
            Qt.MouseButton.NoButton, Qt.KeyboardModifier.NoModifier,
            Qt.ScrollPhase.NoScrollPhase, False,
        )  # fmt: skip
        retry(QApplication.sendEvent, target, event)

    def type_text(self, text: str, element=None, x=None, y=None):
        if element is not None or (x is not None and y is not None):
            self.click(element, x, y)
        for char in text:
            self._send_char(char)

    def keys(self, sequence: str):
        """ "Enter", "Tab", "Shift+Tab", "Escape", "Cmd+A", "Down"... (⌘ = Cmd)."""
        names = {
            "cmd": "Ctrl", "⌘": "Ctrl", "command": "Ctrl", "ctrl": "Meta", "control": "Meta",
            "option": "Alt", "alt": "Alt", "shift": "Shift", "enter": "Return",
            "esc": "Escape", "baixo": "Down", "cima": "Up", "esquerda": "Left", "direita": "Right",
            "espaço": "Space", "espaco": "Space",
        }  # fmt: skip
        combos = []
        for combo in sequence.replace(",", " ").split():
            parts = [names.get(p.strip().lower(), p.strip()) for p in combo.split("+") if p.strip()]
            combos.append("+".join(parts))
        seq = QKeySequence.fromString(", ".join(combos), QKeySequence.SequenceFormat.PortableText)
        if seq.count() == 0 or seq[0].key() == Qt.Key.Key_unknown:
            raise ValueError(f"Tecla desconhecida: {sequence}")
        for k in range(seq.count()):
            self._send_key(seq[k].key(), seq[k].keyboardModifiers())

    def _key_target(self):
        """Para onde vão as teclas: o menu ou lista aberta, senão a janela modal, senão a
        janela da frente. Usa-se a QWindow porque as teclas vão por ela como as do sistema
        (com atalhos, para o widget com foco), mesmo com a app por trás de outras no macOS.
        O PySide às vezes devolve invólucros de objetos já apagados no mesmo endereço; por
        isso cada candidato é verificado."""
        import gc

        from PySide6.QtGui import QGuiApplication

        gc.collect()  # larga invólucros de objetos que o C++ já apagou

        # Cada candidato verifica-se logo a seguir a ser pedido: pedir outros objetos ao
        # PySide entretanto pode invalidar o invólucro.
        # Num menu ou lista de sugestões aberta, a tecla vai para o próprio widget (o
        # invólucro da QWindow dele vem estragado do PySide).
        popup = fresh(QApplication.activePopupWidget(), QWidget)
        if popup is not None:
            return popup
        modal = fresh(QGuiApplication.modalWindow(), QWindow)
        if modal is not None:
            return modal
        return fresh(self._windows()[-1].windowHandle(), QWindow) or self.window

    def _send_char(self, char: str) -> None:
        key = QKeySequence(char.upper())[0].key() if char.strip() else Qt.Key.Key_Space
        if not char.isascii():
            key = Qt.Key.Key_unknown
        self._send_key(key, Qt.KeyboardModifier.NoModifier, char)

    def _send_key(self, key, modifiers, text: str = "") -> None:
        """Uma tecla para a janela da frente, que a entrega ao widget com foco (ou ao menu
        aberto). Com ⌘, Ctrl ou Alt vai pelo QTest, que passa pelos atalhos da app."""
        from PySide6.QtGui import QKeyEvent

        plain = modifiers in (Qt.KeyboardModifier.NoModifier, Qt.KeyboardModifier.ShiftModifier)
        if plain and not text:
            text = {
                Qt.Key.Key_Return: "\r", Qt.Key.Key_Enter: "\r", Qt.Key.Key_Tab: "\t",
                Qt.Key.Key_Space: " ", Qt.Key.Key_Backspace: "\b", Qt.Key.Key_Escape: "\x1b",
            }.get(key, "")  # fmt: skip
        if not plain:
            retry(QTest.keyClick, self._key_target(), key, modifiers)
            return
        # Premir pode fechar a janela que recebeu a tecla (a lista de sugestões de um campo,
        # um diálogo): o largar vai para a janela que estiver então à frente.
        for kind in (QEvent.Type.KeyPress, QEvent.Type.KeyRelease):
            try:
                retry(
                    QApplication.sendEvent,
                    self._key_target(),
                    QKeyEvent(kind, key, modifiers, text),
                )
            except RuntimeError:
                if kind == QEvent.Type.KeyPress:
                    raise

    # ----- vista 3D (para as repetições sem LLM) -----

    def face_point(self, normal) -> tuple[int, int] | None:
        """Um ponto do quadro em cima de uma face da peça virada para ``normal``, visível."""
        import numpy as np

        view = self.window.view
        surface = getattr(self.window, "surface", None)
        if surface is None or view.mesh is None:
            return None
        mesh = surface.mesh
        normals = mesh.face_normals
        wanted = np.flatnonzero(normals @ np.asarray(normal, float) > 0.99)
        renderer = view.plotter.renderer
        widget = view.plotter.interactor
        ratio = widget.devicePixelRatioF()
        height = widget.height()
        triangles = mesh.triangles[wanted]
        order = np.argsort(-mesh.area_faces[wanted])
        for index in order[:40]:
            centre = triangles[index].mean(axis=0)
            renderer.SetWorldPoint(*centre, 1.0)
            renderer.WorldToDisplay()
            dx, dy, _ = renderer.GetDisplayPoint()
            local = QPoint(int(dx / ratio), int(height - dy / ratio))
            if not widget.rect().contains(local):
                continue
            if view.picker.Pick(dx, dy, 0, renderer) and view.picker.GetCellId() >= 0:
                cell = int(view.picker.GetCellId())
                if normals[cell] @ np.asarray(normal, float) > 0.99:
                    g = widget.mapToGlobal(local) - self.last.origin
                    return g.x(), g.y()
        return None


def is_modal_open() -> bool:
    return (
        QApplication.activeModalWidget() is not None or QApplication.activePopupWidget() is not None
    )


__all__ = ["Driver", "Element", "Observation", "QEvent", "is_modal_open"]
