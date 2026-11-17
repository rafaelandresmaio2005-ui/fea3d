"""Read a 3MF project: the geometry of every object and part, and the settings it prints with.

The meshes come from lib3mf (core and production extensions, so the per-object files that
Bambu Studio and Orca Slicer write in ``3D/Objects/`` are followed) and are returned as
trimesh meshes in bed coordinates, in mm. Vertices and triangles are kept exactly as stored:
nothing is merged or repaired here (that is pedido 07).

The settings come from ``project_settings.config`` and ``model_settings.config``
(see :mod:`fea3d.core.slicer.settings`) and are converted to the pedido 02 schemas with
:meth:`Model3MF.print_settings` and :attr:`PrintObject.orientation`.

    python -m fea3d.core.slicer.model3mf part.3mf       # or: fea3d-3mf part.3mf
"""

import argparse
import ctypes
import sys
import zipfile
from collections.abc import Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import lib3mf
import numpy as np
import trimesh
from scipy.spatial.transform import Rotation

from fea3d.core.schemas.printing import Orientation, PrintSettings
from fea3d.core.slicer.archive import (
    MAIN_MODEL,
    MODEL_SETTINGS,
    PROJECT_SETTINGS,
    SlicerFileError,
    read_project_settings,
    read_xml,
)
from fea3d.core.slicer.model_settings import (
    ModelSettings,
    ObjectSettings,
    PartKind,
    PartSettings,
    PlateSettings,
    parse_model_settings,
)
from fea3d.core.slicer.settings import SettingsError, SlicerSettings, print_settings
from fea3d.core.yaml_io import to_yaml

#: lib3mf warnings that do not affect the geometry: the slicers' own metadata and namespace,
#: and UUIDs (required by the production extension, unused here) that sliced files omit.
_IGNORED_LIB3MF_WARNINGS = {
    "Unknown Model Metadata.",
    "Invalid Attribute in namespace.",
    "A UUID for a build, build item or object is missing.",
}

#: Files that hold settings this reader does not apply yet; their presence is reported.
_NOT_APPLIED = {
    "Metadata/layer_config_ranges.xml": "height range modifiers",
    "Metadata/layer_heights_profile.txt": "variable layer height",
}


@dataclass(frozen=True, eq=False)
class Part:
    settings: PartSettings
    #: Triangles in bed coordinates (mm), exactly as stored in the file.
    mesh: trimesh.Trimesh

    @property
    def name(self) -> str:
        return self.settings.name

    @property
    def kind(self) -> PartKind | str:
        return self.settings.kind


@dataclass(frozen=True, eq=False)
class PrintObject:
    settings: ObjectSettings
    #: Build item transform (4x4, column vectors): object coordinates to bed coordinates.
    transform: np.ndarray
    parts: tuple[Part, ...]
    plates: tuple[int, ...] = ()

    @property
    def id(self) -> int:
        return self.settings.id

    @property
    def name(self) -> str:
        return self.settings.name

    @property
    def filament(self) -> int:
        """Filament slot (1-based); slot 1 when the file does not say."""
        return self.settings.filament or 1

    @property
    def solids(self) -> tuple[Part, ...]:
        return tuple(p for p in self.parts if p.kind == PartKind.NORMAL)

    @property
    def modifiers(self) -> tuple[Part, ...]:
        return tuple(p for p in self.parts if p.kind != PartKind.NORMAL)

    def mesh(self) -> trimesh.Trimesh:
        """The printed body: all normal parts together (modifiers and negative parts left out)."""
        meshes = [p.mesh for p in self.solids]
        if not meshes:
            return trimesh.Trimesh()
        return meshes[0].copy() if len(meshes) == 1 else trimesh.util.concatenate(meshes)

    @property
    def orientation(self) -> Orientation:
        """Rotation of the object on the bed (scale removed), as the schema of pedido 02."""
        rotation, _ = _rotation_and_scale(self.transform)
        rx, ry, rz = Rotation.from_matrix(rotation).as_euler("xyz", degrees=True)
        return Orientation(rx=_clean(rx), ry=_clean(ry), rz=_clean(rz))

    @property
    def scale(self) -> tuple[float, float, float]:
        _, scale = _rotation_and_scale(self.transform)
        return tuple(float(s) for s in scale)


@dataclass
class Model3MF:
    path: Path
    model_metadata: dict[str, str] = field(default_factory=dict)
    settings: SlicerSettings = field(default_factory=SlicerSettings)
    objects: list[PrintObject] = field(default_factory=list)
    plates: list[PlateSettings] = field(default_factory=list)
    #: Things that were not read or not applied; empty when nothing was lost.
    warnings: list[str] = field(default_factory=list)
    #: Zip entries this reader does not use (thumbnails, pictures, slicer caches).
    unread_entries: list[str] = field(default_factory=list)

    def object(self, name_or_id: str | int) -> PrintObject:
        for obj in self.objects:
            if name_or_id in (obj.id, obj.name):
                return obj
        names = ", ".join(repr(o.name) for o in self.objects) or "none"
        raise KeyError(f"no object {name_or_id!r} in {self.path.name} (objects: {names})")

    def settings_for(self, obj: PrintObject, part: Part | None = None) -> dict[str, Any]:
        """Effective settings: resolved, on the object's filament, with its overrides."""
        layers = [obj.settings.overrides]
        filament = obj.filament
        if part is not None:
            layers.append(part.settings.overrides)
            filament = part.settings.filament or filament
        return self.settings.effective(filament, *layers)

    def print_settings(self, obj: PrintObject, part: Part | None = None) -> PrintSettings:
        return print_settings(self.settings_for(obj, part))


def read_3mf(path: str | Path) -> Model3MF:
    path = Path(path)
    if not path.is_file():
        raise SlicerFileError(f"{path} does not exist")
    if not zipfile.is_zipfile(path):
        raise SlicerFileError(f"{path.name} is not a 3MF (not a zip file)")

    result = Model3MF(path=path)
    with zipfile.ZipFile(path) as archive:
        names = set(archive.namelist())
        if MAIN_MODEL not in names:
            raise SlicerFileError(f"{path.name} is a zip but not a 3MF (no {MAIN_MODEL})")
        model_settings = ModelSettings()
        if MODEL_SETTINGS in names:
            model_settings = parse_model_settings(read_xml(archive, MODEL_SETTINGS))
        if PROJECT_SETTINGS in names:
            result.settings = SlicerSettings(read_project_settings(archive))
        result.plates = list(model_settings.plates)
        for name, what in _NOT_APPLIED.items():
            if name in names:
                result.warnings.append(f"{what} ({name}) are not applied yet")
        used = {MAIN_MODEL, MODEL_SETTINGS, PROJECT_SETTINGS}
        result.unread_entries = sorted(
            n
            for n in names
            if n not in used
            and not n.endswith("/")
            and not (n.startswith("3D/") and n.endswith(".model"))
            and not n.endswith(".rels")
            and n != "[Content_Types].xml"
        )

    model, lib_warnings = _load(path)
    result.warnings.extend(lib_warnings)
    result.model_metadata = _model_metadata(model)
    result.objects = _objects(model, model_settings, result.warnings)
    result.warnings.extend(result.settings.warnings)
    if not result.objects:
        result.warnings.append(
            "no geometry: a sliced .gcode.3mf from Bambu Studio keeps only the G-code; "
            "open the project 3MF"
        )
    return result


def _load(path: Path) -> tuple[Any, list[str]]:
    wrapper = lib3mf.get_wrapper()
    model = wrapper.CreateModel()
    reader = model.QueryReader("3mf")
    reader.SetStrictModeActive(False)
    try:
        reader.ReadFromFile(str(path))
    except lib3mf.ELib3MFException as error:
        raise SlicerFileError(f"lib3mf cannot read {path.name}: {error}") from None
    warnings = []
    for i in range(reader.GetWarningCount()):
        _, message = reader.GetWarning(i)
        if message not in _IGNORED_LIB3MF_WARNINGS:
            warnings.append(f"lib3mf: {message}")
    return model, sorted(set(warnings))


def _model_metadata(model: Any) -> dict[str, str]:
    group = model.GetMetaDataGroup()
    found = {}
    for i in range(group.GetMetaDataCount()):
        item = group.GetMetaData(i)
        found[item.GetName()] = item.GetValue()
    return found


def _objects(model: Any, model_settings: ModelSettings, warnings: list[str]) -> list[PrintObject]:
    by_id = {o.id: o for o in model_settings.objects}
    objects = []
    items = model.GetBuildItems()
    while items.MoveNext():
        item = items.GetCurrent()
        resource = item.GetObjectResource()
        object_id = resource.GetModelResourceID()
        item_transform = _matrix(item.GetObjectTransform())
        settings = by_id.pop(object_id, None) or ObjectSettings(
            id=object_id, name=resource.GetName() or f"object {object_id}", filament=None
        )
        part_settings = {p.id: p for p in settings.parts}
        parts = []
        for position, (mesh_object, transform) in enumerate(_meshes(model, resource), start=1):
            part_id = mesh_object.GetModelResourceID()
            ps = part_settings.pop(part_id, None)
            if ps is None:
                ps = PartSettings(
                    id=part_id,
                    name=mesh_object.GetName() or f"part {position}",
                    kind=PartKind.NORMAL,
                    filament=None,
                )
            vertices, triangles = _arrays(mesh_object)
            mesh = trimesh.Trimesh(vertices, triangles, process=False, validate=False)
            mesh.apply_transform(item_transform @ transform)
            parts.append(Part(ps, mesh))
        for missing in part_settings.values():
            warnings.append(f"{settings.name}: part {missing.name!r} has no mesh in the 3MF")
        objects.append(
            PrintObject(
                settings=settings,
                transform=item_transform,
                parts=tuple(parts),
                plates=tuple(model_settings.plates_of(object_id)),
            )
        )
        if np.linalg.det(item_transform[:3, :3]) < 0:
            warnings.append(f"{settings.name}: mirrored on the bed")
    for missing in by_id.values():
        warnings.append(f"object {missing.name!r} is not on the build plate (no build item)")
    return objects


def _meshes(model: Any, resource: Any) -> list[tuple[Any, np.ndarray]]:
    """Mesh objects under ``resource``, each with its transform relative to ``resource``."""
    if resource.IsMeshObject():
        return [(model.GetMeshObjectByID(resource.GetResourceID()), np.eye(4))]
    if not resource.IsComponentsObject():
        return []
    found = []
    components = model.GetComponentsObjectByID(resource.GetResourceID())
    for i in range(components.GetComponentCount()):
        component = components.GetComponent(i)
        transform = _matrix(component.GetTransform()) if component.HasTransform() else np.eye(4)
        for mesh, inner in _meshes(model, component.GetObjectResource()):
            found.append((mesh, transform @ inner))
    return found


def _matrix(transform: Any) -> np.ndarray:
    """3MF transform (4 rows of 3, row vectors) as a 4x4 matrix for column vectors."""
    matrix = np.eye(4)
    for row in range(4):
        for col in range(3):
            matrix[col, row] = transform.Fields[row][col]
    return matrix


def _arrays(mesh: Any) -> tuple[np.ndarray, np.ndarray]:
    """Vertices (n x 3, float64) and triangles (m x 3, int64) of a lib3mf mesh object."""
    n_vertices, n_triangles = mesh.GetVertexCount(), mesh.GetTriangleCount()
    try:
        vertices = _buffer(mesh, "getvertices", lib3mf.Position, n_vertices, np.float32)
        triangles = _buffer(mesh, "gettriangleindices", lib3mf.Triangle, n_triangles, np.uint32)
    except (AttributeError, TypeError):  # private binding API changed: use the slow public one
        vertices = np.array([v.Coordinates[:] for v in mesh.GetVertices()], dtype=np.float32)
        triangles = np.array([t.Indices[:] for t in mesh.GetTriangleIndices()], dtype=np.uint32)
    return (
        vertices.reshape(n_vertices, 3).astype(np.float64),
        triangles.reshape(n_triangles, 3).astype(np.int64),
    )


def _buffer(mesh: Any, function: str, item: type, count: int, dtype: type) -> np.ndarray:
    # The public GetVertices() builds one Python object per vertex, which takes seconds on
    # large meshes; this calls the same C function and reads its buffer directly.
    buffer = (item * count)()
    needed = ctypes.c_uint64(0)
    call = getattr(mesh._wrapper.lib, f"lib3mf_meshobject_{function}")
    mesh._wrapper.checkError(mesh, call(mesh._handle, ctypes.c_uint64(count), needed, buffer))
    return np.frombuffer(buffer, dtype=dtype).copy()


def _rotation_and_scale(transform: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    linear = transform[:3, :3]
    scale = np.linalg.norm(linear, axis=0)
    rotation = linear / scale
    if np.linalg.det(rotation) < 0:  # mirrored: report the rotation of the mirrored part
        rotation = rotation @ np.diag([-1.0, 1.0, 1.0])
        scale = scale * np.array([-1.0, 1.0, 1.0])
    return rotation, scale


def _clean(angle: float) -> float:
    """Round away float noise (1e-14 deg, -0.0) so a plain 90 deg reads as 90."""
    rounded = round(float(angle), 9)
    return 0.0 if rounded == 0 else rounded


def format_report(model: Model3MF) -> str:
    out = [f"{model.path.name}: {len(model.objects)} object(s)"]
    if "Application" in model.model_metadata:
        out.append(f"Application: {model.model_metadata['Application']}")
    if model.settings.variant:
        out.append(f"Nozzle variant: {model.settings.variant}")
    for obj in model.objects:
        body = obj.mesh()
        lo, hi = body.bounds if len(body.faces) else (np.zeros(3), np.zeros(3))
        out += [
            "",
            f"Object {obj.id}: {obj.name}",
            f"  filament {obj.filament}, plate(s) {', '.join(map(str, obj.plates)) or 'none'}",
            "  size " + " x ".join(f"{d:.2f}" for d in hi - lo) + " mm, "
            f"bottom at z = {lo[2]:.3f} mm",
        ]
        for part in obj.parts:
            m = part.mesh
            closed = "closed" if m.is_watertight else "NOT closed"
            volume = f", {m.volume:.1f} mm³" if m.is_watertight else ""
            out.append(f"  {part.kind} {part.name!r}: {len(m.faces)} triangles, {closed}{volume}")
        out.append("  orientation: " + _inline(obj.orientation))
        for part in (None, *obj.modifiers):
            label = "print settings" if part is None else f"settings in {part.name!r}"
            try:
                out.append(f"  {label}: " + _inline(model.print_settings(obj, part)))
            except SettingsError as error:
                out.append(f"  {label}: cannot convert ({error})")
    if model.warnings:
        out += ["", "Warnings:"] + [f"  - {w}" for w in model.warnings]
    return "\n".join(out)


def _inline(schema: Any) -> str:
    return to_yaml(schema).strip().replace("\n", ", ")


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="fea3d-3mf",
        description="Read the geometry and print settings of every object in a 3MF project.",
    )
    parser.add_argument("file", type=Path, help=".3mf project from Bambu Studio or Orca Slicer")
    args = parser.parse_args(argv)
    try:
        model = read_3mf(args.file)
    except SlicerFileError as error:
        print(f"fea3d-3mf: {error}", file=sys.stderr)
        return 1
    print(format_report(model))
    return 0


if __name__ == "__main__":
    sys.exit(main())
