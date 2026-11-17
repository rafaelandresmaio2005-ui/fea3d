"""Parsing Metadata/model_settings.config."""

from xml.etree import ElementTree

from fea3d.core.slicer.model_settings import PartKind, parse_model_settings


def test_objects_parts_and_plates():
    root = ElementTree.fromstring(
        """<config>
          <object id="7">
            <metadata key="name" value="arm"/>
            <metadata key="extruder" value="3"/>
            <metadata key="wall_loops" value="4"/>
            <part id="1" subtype="normal_part"><metadata key="matrix" value="1 0 0"/></part>
            <part id="2" subtype="text_part"><metadata key="extruder" value="2"/></part>
            <part subtype="negative_part"/>
          </object>
          <object><metadata key="extruder" value="x"/></object>
          <plate><metadata key="plater_id" value="2"/>
            <model_instance><metadata key="object_id" value="7"/></model_instance>
          </plate>
          <plate><metadata key="plater_id" value="?"/></plate>
        </config>"""
    )
    settings = parse_model_settings(root)
    arm, unnamed = settings.objects
    assert (arm.id, arm.name, arm.filament, arm.overrides) == (7, "arm", 3, {"wall_loops": "4"})
    assert [p.kind for p in arm.parts] == [PartKind.NORMAL, "text_part", PartKind.NEGATIVE]
    assert arm.parts[0].overrides == {}  # matrix is not a setting
    assert arm.parts[1].filament == 2
    assert (arm.parts[2].id, arm.parts[2].name) == (3, "part 3")
    assert (unnamed.id, unnamed.name, unnamed.filament) == (2, "object 2", None)
    assert [(p.index, p.object_ids) for p in settings.plates] == [(2, (7,)), (2, ())]
    assert settings.plates_of(7) == [2]
