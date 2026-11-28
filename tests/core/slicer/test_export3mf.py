"""Export a 3MF with changed print settings (pedido 28)."""

import zipfile

import pytest

from fea3d.core.slicer.archive import MODEL_SETTINGS
from fea3d.core.slicer.export3mf import export_3mf, with_settings
from fea3d.core.slicer.model3mf import read_3mf

from .conftest import make_bambu_3mf  # noqa: F401 (fixture)


def test_the_object_gets_the_settings_and_the_rest_stays(make_bambu_3mf, tmp_path):  # noqa: F811
    source = make_bambu_3mf()
    before = read_3mf(source)
    obj = before.objects[0]
    settings = {"wall_loops": "5", "sparse_infill_density": "35%"}
    out = export_3mf(source, tmp_path / "recommended.3mf", obj.id, settings)
    after = read_3mf(out)
    values = after.settings_for(after.object(obj.id))
    assert values["wall_loops"] == "5"
    assert values["sparse_infill_density"] == "35%"
    # Everything else is copied as it was: geometry, profiles, thumbnails.
    assert len(after.objects) == len(before.objects)
    assert after.object(obj.id).mesh().volume == pytest.approx(obj.mesh().volume)
    with zipfile.ZipFile(source) as a, zipfile.ZipFile(out) as b:
        assert set(a.namelist()) == set(b.namelist())
        for name in a.namelist():
            if name != MODEL_SETTINGS:
                assert a.read(name) == b.read(name), name
    again = export_3mf(out, tmp_path / "again.3mf", obj.id, {"wall_loops": "3"})
    values = read_3mf(again).settings_for(read_3mf(again).object(obj.id))
    assert values["wall_loops"] == "3"  # replaced, not repeated
    assert values["sparse_infill_density"] == "35%"


def test_settings_go_before_the_parts():
    xml = '<config><object id="2"><metadata key="name" value="a"/><part id="1"/></object></config>'
    text = with_settings(xml, 2, {"wall_loops": "4"})
    assert text.index('key="wall_loops"') < text.index("<part")
    new = with_settings("<config></config>", 7, {"wall_loops": "4"})
    assert '<object id="7">' in new


def test_the_project_is_not_overwritten(make_bambu_3mf):  # noqa: F811
    source = make_bambu_3mf()
    with pytest.raises(ValueError, match="another file"):
        export_3mf(source, source, 2, {"wall_loops": "4"})
