"""Export a 3MF with changed print settings (pedido 28), for the slicer to open.

The project 3MF is copied file by file; only ``Metadata/model_settings.config`` changes:
the object gets the settings as per-object settings (``<metadata key=... value=...>``,
as Bambu Studio and Orca Slicer write them when a setting is changed for one object in
their object list), so the rest of the plate and the project's profiles stay as they
were. Slicing that 3MF gives the G-code for the N2 check (pedido 27).
"""

import zipfile
from pathlib import Path
from xml.etree import ElementTree

from fea3d.core.slicer.archive import MODEL_SETTINGS

EMPTY_SETTINGS = '<?xml version="1.0" encoding="UTF-8"?>\n<config>\n</config>\n'


def _set_metadata(element: ElementTree.Element, key: str, value: str) -> None:
    for meta in element.findall("metadata"):
        if meta.get("key") == key:
            meta.set("value", value)
            return
    new = ElementTree.SubElement(element, "metadata")
    new.set("key", key)
    new.set("value", value)


def with_settings(xml: str, object_id: int, settings: dict[str, str]) -> str:
    """``model_settings.config`` text with ``settings`` on the object ``object_id``."""
    root = ElementTree.fromstring(xml)
    target = next((o for o in root.iter("object") if o.get("id") == str(object_id)), None)
    if target is None:
        target = ElementTree.Element("object", {"id": str(object_id)})
        root.insert(0, target)
    # Settings go before the parts, as the slicers write them.
    for key, value in settings.items():
        _set_metadata(target, key, str(value))
    parts = target.findall("part")
    for part in parts:
        target.remove(part)
        target.append(part)
    ElementTree.indent(root, space="  ")
    return '<?xml version="1.0" encoding="UTF-8"?>\n' + ElementTree.tostring(root, "unicode") + "\n"


def export_3mf(
    source: str | Path, destination: str | Path, object_id: int, settings: dict[str, str]
) -> Path:
    """A copy of ``source`` with ``settings`` set on the object ``object_id``."""
    source, destination = Path(source), Path(destination)
    if source.resolve() == destination.resolve():
        raise ValueError("export to another file: the project 3MF stays as it is")
    with zipfile.ZipFile(source) as original:
        names = original.namelist()
        xml = (
            original.read(MODEL_SETTINGS).decode("utf-8")
            if MODEL_SETTINGS in names
            else EMPTY_SETTINGS
        )
        changed = with_settings(xml, object_id, settings)
        temporary = destination.with_name(destination.name + ".part")
        with zipfile.ZipFile(temporary, "w", zipfile.ZIP_DEFLATED) as copy:
            for info in original.infolist():
                if info.filename == MODEL_SETTINGS:
                    continue
                copy.writestr(info, original.read(info.filename))
            copy.writestr(MODEL_SETTINGS, changed)
    temporary.replace(destination)
    return destination
