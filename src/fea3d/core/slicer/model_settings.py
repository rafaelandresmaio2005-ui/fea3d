"""``Metadata/model_settings.config``: objects, their parts and modifiers, and the plates.

Bambu Studio and Orca Slicer write it as::

    <config>
      <object id="2">                                  (same id as in 3D/3dmodel.model)
        <metadata key="name" value="bracket.stl"/>
        <metadata key="extruder" value="1"/>           (filament slot, 1-based)
        <metadata key="sparse_infill_density" value="40%"/>   (per-object override)
        <part id="1" subtype="normal_part">            (id = component object id)
          <metadata key="name" value="bracket.stl"/>
          <metadata key="matrix" value="..."/>
        </part>
        <part id="5" subtype="modifier_part">          (or negative_part, support_blocker,
          <metadata key="wall_loops" value="5"/>        support_enforcer)
        </part>
      </object>
      <plate>
        <metadata key="plater_id" value="1"/>
        <metadata key="gcode_file" value="Metadata/plate_1.gcode"/>
        <model_instance><metadata key="object_id" value="2"/></model_instance>
      </plate>
    </config>
"""

from dataclasses import dataclass, field
from enum import StrEnum
from xml.etree import ElementTree

#: Metadata keys that describe an object or part rather than change a setting.
#: source_* only record where a part came from (file, object, offset).
_NOT_SETTINGS = {"name", "extruder", "matrix"}


class PartKind(StrEnum):
    NORMAL = "normal_part"
    MODIFIER = "modifier_part"
    NEGATIVE = "negative_part"
    SUPPORT_BLOCKER = "support_blocker"
    SUPPORT_ENFORCER = "support_enforcer"


@dataclass(frozen=True)
class PartSettings:
    id: int
    name: str
    kind: PartKind | str  # str when the slicer writes a subtype we do not know
    #: Filament slot (1-based) when the part has its own; None means the object's.
    filament: int | None
    #: Settings changed for this part only.
    overrides: dict[str, str] = field(default_factory=dict)


@dataclass(frozen=True)
class ObjectSettings:
    id: int
    name: str
    filament: int | None
    overrides: dict[str, str] = field(default_factory=dict)
    parts: tuple[PartSettings, ...] = ()


@dataclass(frozen=True)
class PlateSettings:
    index: int
    gcode_file: str | None
    object_ids: tuple[int, ...] = ()


@dataclass(frozen=True)
class ModelSettings:
    objects: tuple[ObjectSettings, ...] = ()
    plates: tuple[PlateSettings, ...] = ()

    def plates_of(self, object_id: int) -> list[int]:
        return sorted(p.index for p in self.plates if object_id in p.object_ids)


def is_setting(key: str) -> bool:
    return key not in _NOT_SETTINGS and not key.startswith("source_")


def metadata(element: ElementTree.Element) -> dict[str, str]:
    """The ``<metadata key=... value=...>`` children of ``element``."""
    return {
        m.get("key", ""): m.get("value", "")
        for m in element.findall("metadata")
        if m.get("key") is not None
    }


def to_int(text: str | None) -> int | None:
    try:
        return int(text) if text is not None else None
    except ValueError:
        return None


def parse_model_settings(root: ElementTree.Element) -> ModelSettings:
    return ModelSettings(
        objects=tuple(_object(e, n) for n, e in enumerate(root.iter("object"), start=1)),
        plates=tuple(_plate(e, n) for n, e in enumerate(root.iter("plate"), start=1)),
    )


def _object(element: ElementTree.Element, position: int) -> ObjectSettings:
    meta = metadata(element)
    object_id = to_int(element.get("id"))
    if object_id is None:
        object_id = position
    return ObjectSettings(
        id=object_id,
        name=meta.get("name") or f"object {object_id}",
        filament=to_int(meta.get("extruder")),
        overrides={k: v for k, v in meta.items() if is_setting(k)},
        parts=tuple(_part(p, n) for n, p in enumerate(element.findall("part"), start=1)),
    )


def _part(element: ElementTree.Element, position: int) -> PartSettings:
    meta = metadata(element)
    subtype = element.get("subtype", PartKind.NORMAL)
    part_id = to_int(element.get("id"))
    if part_id is None:
        part_id = position
    return PartSettings(
        id=part_id,
        name=meta.get("name") or f"part {part_id}",
        kind=PartKind(subtype) if subtype in PartKind else subtype,
        filament=to_int(meta.get("extruder")),
        overrides={k: v for k, v in meta.items() if is_setting(k)},
    )


def _plate(element: ElementTree.Element, position: int) -> PlateSettings:
    meta = metadata(element)
    index = to_int(meta.get("plater_id"))
    object_ids = (to_int(metadata(i).get("object_id")) for i in element.iter("model_instance"))
    return PlateSettings(
        index=position if index is None else index,
        gcode_file=meta.get("gcode_file") or None,
        object_ids=tuple(i for i in object_ids if i is not None),
    )
