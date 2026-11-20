"""Translations: Qt Linguist .ts files in ``ui/translations``, read directly.

The interface is written in English (``self.tr("...")``); ``fea3d_pt.ts`` holds the
Portuguese. The .ts files can be edited in Qt Linguist (``pyside6-linguist``) and need no
compile step: :class:`TsTranslator` reads them as they are.
"""

from pathlib import Path
from xml.etree import ElementTree

from PySide6.QtCore import QCoreApplication, QTranslator

TRANSLATIONS = Path(__file__).parent / "translations"


def read_ts(path: str | Path) -> dict[tuple[str, str], str]:
    """{(context, source): translation} of a .ts file (unfinished entries left out)."""
    table = {}
    root = ElementTree.parse(path).getroot()
    for context in root.iter("context"):
        name = context.findtext("name", "")
        for message in context.iter("message"):
            source = message.findtext("source", "")
            translation = message.find("translation")
            if translation is None or translation.get("type") in ("unfinished", "obsolete"):
                continue
            if translation.text:
                table[(name, source)] = translation.text
    return table


class TsTranslator(QTranslator):
    def __init__(self, table: dict[tuple[str, str], str], parent=None):
        super().__init__(parent)
        self.table = table

    def translate(self, context, source, disambiguation=None, n=-1):
        # None (a null QString) means "not translated here": Qt then keeps the source or
        # asks the next translator. An empty string would blank Qt's own texts (the macOS
        # application menu, dialog buttons).
        return self.table.get((context, source))

    def isEmpty(self) -> bool:
        return not self.table


_installed: TsTranslator | None = None


def install_language(code: str) -> None:
    """Translate the interface into ``code`` ("en": no translation)."""
    global _installed
    app = QCoreApplication.instance()
    if _installed is not None:
        app.removeTranslator(_installed)
        _installed = None
    path = TRANSLATIONS / f"fea3d_{code}.ts"
    if code != "en" and path.exists():
        _installed = TsTranslator(read_ts(path), app)
        app.installTranslator(_installed)
