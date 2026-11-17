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
from fea3d.core.slicer.model_settings import ModelSettings, PartKind, parse_model_settings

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
            result.model_metadata = _model_metadata(read_xml(archive, MAIN_MODEL))
        if PROJECT_SETTINGS in names:
            result.settings = read_project_settings(archive)
            result.settings_source = PROJECT_SETTINGS
        if MODEL_SETTINGS in names:
            model_settings = parse_model_settings(read_xml(archive, MODEL_SETTINGS))
            result.plates = [Plate(p.index, p.gcode_file) for p in model_settings.plates]
            result.objects = _objects(model_settings)
        if SLICE_INFO in names:
            root = read_xml(archive, SLICE_INFO)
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


def read_xml(archive: zipfile.ZipFile, name: str) -> ElementTree.Element:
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


def read_project_settings(archive: zipfile.ZipFile) -> dict[str, Any]:
    try:
        settings = json.loads(archive.read(PROJECT_SETTINGS))
    except (json.JSONDecodeError, UnicodeDecodeError) as error:
        raise SlicerFileError(f"{PROJECT_SETTINGS} is not valid JSON: {error}") from None
    if not isinstance(settings, dict):
        raise SlicerFileError(f"{PROJECT_SETTINGS} does not hold a settings object")
    return settings


def _objects(settings: ModelSettings) -> list[ObjectInfo]:
    objects = []
    for obj in settings.objects:
        overrides = dict(obj.overrides)
        for part in obj.parts:
            if part.kind == PartKind.NORMAL:
                continue
            label = f"{part.kind} '{part.name}'"
            overrides[label] = ""
            for key, value in part.overrides.items():
                overrides[f"{label}: {key}"] = value
        objects.append(
            ObjectInfo(
                obj.name,
                len(obj.parts),
                overrides,
                filament=obj.filament,
                plates=settings.plates_of(obj.id),
            )
        )
    return objects
