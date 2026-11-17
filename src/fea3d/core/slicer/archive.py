"""Open a 3MF project, a sliced .gcode.3mf or a plain G-code file and summarise it.

Bambu Studio and Orca Slicer both write a 3MF (a zip) with:

- ``3D/3dmodel.model``: model metadata (application, title, designer, licence) and,
  in a project, the build items; meshes may live in ``3D/Objects/*.model``.
- ``Metadata/project_settings.config``: the resolved settings, as JSON.
- ``Metadata/model_settings.config``: plates, objects, parts and per-object overrides.
- ``Metadata/slice_info.config`` and ``Metadata/plate_N.gcode``: only when sliced.

Nothing is extracted to disk; G-code is read as a stream.
"""

import io
import json
import zipfile
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any
from xml.etree import ElementTree

from fea3d.core.slicer.gcode_markers import MarkerReport, scan_gcode

PROJECT_SETTINGS = "Metadata/project_settings.config"
MODEL_SETTINGS = "Metadata/model_settings.config"
SLICE_INFO = "Metadata/slice_info.config"
MAIN_MODEL = "3D/3dmodel.model"
_MODEL_METADATA = ("Application", "Title", "Designer", "License", "CreationDate")


class SlicerFileError(ValueError):
    """The file is not a 3MF or G-code file that can be read."""


@dataclass(frozen=True)
class Entry:
    name: str
    size: int
    compressed_size: int


@dataclass
class ObjectInfo:
    name: str
    parts: int = 0
    #: Settings changed for this object only (modifiers and per-object overrides).
    overrides: dict[str, str] = field(default_factory=dict)
    #: Filament slot (1-based), from the object's "extruder" metadata.
    filament: int | None = None
    #: Plates holding an instance of this object.
    plates: list[int] = field(default_factory=list)


@dataclass
class Plate:
    index: int
    gcode_file: str | None


@dataclass
class SlicerFile:
    path: Path
    kind: str  # "sliced 3MF", "project 3MF" or "G-code"
    entries: list[Entry] = field(default_factory=list)
    model_metadata: dict[str, str] = field(default_factory=dict)
    settings: dict[str, Any] = field(default_factory=dict)
    settings_source: str | None = None
    plates: list[Plate] = field(default_factory=list)
    objects: list[ObjectInfo] = field(default_factory=list)
    mesh_files: list[str] = field(default_factory=list)
    filaments_used: list[dict[str, str]] = field(default_factory=list)
    gcode: dict[str, MarkerReport] = field(default_factory=dict)

    @property
    def printer_model(self) -> str | None:
        value = self.settings.get("printer_model")
        return value if isinstance(value, str) and value else None


def read_slicer_file(path: str | Path) -> SlicerFile:
    path = Path(path)
    if not path.is_file():
        raise SlicerFileError(f"{path} does not exist")
    if zipfile.is_zipfile(path):
        return _read_3mf(path)
    if path.suffix.lower() in (".gcode", ".gco", ".g"):
        return _read_gcode(path)
    raise SlicerFileError(f"{path.name} is neither a 3MF (zip) nor a G-code file")


def _read_gcode(path: Path) -> SlicerFile:
    with path.open(encoding="utf-8", errors="replace") as stream:
        report = scan_gcode(stream)
    result = SlicerFile(path=path, kind="G-code", gcode={path.name: report})
    if report.config:
        result.settings = dict(report.config)
        result.settings_source = "G-code config block"
    return result


def _read_3mf(path: Path) -> SlicerFile:
    try:
        archive = zipfile.ZipFile(path)
    except zipfile.BadZipFile as error:
        raise SlicerFileError(f"{path.name} is not a valid zip: {error}") from None
    with archive:
        names = set(archive.namelist())
        if MAIN_MODEL not in names:  # [Content_Types].xml alone would also match a .docx
            raise SlicerFileError(f"{path.name} is a zip but not a 3MF (no {MAIN_MODEL})")

        gcode_files = sorted(
            n for n in names if n.startswith("Metadata/") and n.lower().endswith(".gcode")
        )
        result = SlicerFile(
            path=path,
            kind="sliced 3MF" if gcode_files else "project 3MF",
            entries=[
                Entry(i.filename, i.file_size, i.compress_size)
                for i in sorted(archive.infolist(), key=lambda i: i.filename)
                if not i.is_dir()
            ],
            mesh_files=sorted(
                n for n in names if n.startswith("3D/") and n.endswith(".model") and n != MAIN_MODEL
            ),
        )

        if MAIN_MODEL in names:
            result.model_metadata = _model_metadata(_xml(archive, MAIN_MODEL))
        if PROJECT_SETTINGS in names:
            result.settings = _project_settings(archive)
            result.settings_source = PROJECT_SETTINGS
        if MODEL_SETTINGS in names:
            root = _xml(archive, MODEL_SETTINGS)
            result.plates = _plates(root)
            result.objects = _objects(root)
        if SLICE_INFO in names:
            root = _xml(archive, SLICE_INFO)
            result.filaments_used = [dict(f.attrib) for f in root.iter("filament")]
            if not result.objects:
                result.objects = [ObjectInfo(o.get("name", "?")) for o in root.iter("object")]

        for name in gcode_files:
            with archive.open(name) as raw:
                text = io.TextIOWrapper(raw, encoding="utf-8", errors="replace")
                result.gcode[name] = scan_gcode(text)
        if not result.settings and result.gcode:
            first = next(iter(result.gcode.values()))
            if first.config:
                result.settings, result.settings_source = dict(first.config), "G-code config block"
    return result


def _xml(archive: zipfile.ZipFile, name: str) -> ElementTree.Element:
    try:
        return ElementTree.fromstring(archive.read(name))
    except ElementTree.ParseError as error:
        raise SlicerFileError(f"{name} is not valid XML: {error}") from None


def _local(tag: str) -> str:
    return tag.rsplit("}", 1)[-1]


def _model_metadata(root: ElementTree.Element) -> dict[str, str]:
    found = {}
    for element in root:
        if _local(element.tag) == "metadata" and element.get("name") in _MODEL_METADATA:
            found[element.get("name")] = (element.text or "").strip()
    return found


def _project_settings(archive: zipfile.ZipFile) -> dict[str, Any]:
    try:
        settings = json.loads(archive.read(PROJECT_SETTINGS))
    except (json.JSONDecodeError, UnicodeDecodeError) as error:
        raise SlicerFileError(f"{PROJECT_SETTINGS} is not valid JSON: {error}") from None
    if not isinstance(settings, dict):
        raise SlicerFileError(f"{PROJECT_SETTINGS} does not hold a settings object")
    return settings


def _metadata(element: ElementTree.Element) -> dict[str, str]:
    return {
        m.get("key", ""): m.get("value", "")
        for m in element.findall("metadata")
        if m.get("key") is not None
    }


def _plates(root: ElementTree.Element) -> list[Plate]:
    plates = []
    for element in root.iter("plate"):
        meta = _metadata(element)
        try:
            index = int(meta.get("plater_id", len(plates) + 1))
        except ValueError:
            index = len(plates) + 1
        plates.append(Plate(index, meta.get("gcode_file") or None))
    return plates


_NOT_OVERRIDES = {"name", "extruder", "matrix"}


def _is_override(key: str) -> bool:
    # source_* keys only record where a part came from (file, object, offset).
    return key not in _NOT_OVERRIDES and not key.startswith("source_")


def _int(text: str | None) -> int | None:
    try:
        return int(text) if text is not None else None
    except ValueError:
        return None


def _plates_by_object(root: ElementTree.Element) -> dict[str, list[int]]:
    found: dict[str, list[int]] = {}
    for plate in root.iter("plate"):
        index = _int(_metadata(plate).get("plater_id"))
        for instance in plate.iter("model_instance"):
            object_id = _metadata(instance).get("object_id")
            if object_id is not None and index is not None:
                found.setdefault(object_id, []).append(index)
    return found


def _objects(root: ElementTree.Element) -> list[ObjectInfo]:
    plates = _plates_by_object(root)
    objects = []
    for element in root.iter("object"):
        meta = _metadata(element)
        overrides = {k: v for k, v in meta.items() if _is_override(k)}
        parts = element.findall("part")
        for part in parts:
            # Bambu and Orca mark modifiers with subtype="modifier_part" (also
            # negative_part, support_blocker, support_enforcer) on the <part> element.
            kind = part.get("subtype", "normal_part")
            if kind == "normal_part":
                continue
            part_meta = _metadata(part)
            label = f"{kind} '{part_meta.get('name', '?')}'"
            overrides[label] = ""
            for key, value in part_meta.items():
                if _is_override(key):
                    overrides[f"{label}: {key}"] = value
        name = meta.get("name", f"object {element.get('id', '?')}")
        objects.append(
            ObjectInfo(
                name,
                len(parts),
                overrides,
                filament=_int(meta.get("extruder")),
                plates=sorted(plates.get(element.get("id", ""), [])),
            )
        )
    return objects
