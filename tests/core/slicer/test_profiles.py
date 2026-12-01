"""Slicer presets with inheritance (pedido 22): synthetic folders, then the installed ones."""

import json
import zipfile
from pathlib import Path

import pytest

from fea3d.core.slicer.profiles import (
    KINDS,
    ProfileError,
    ProfileLibrary,
    installed_libraries,
    load_slicer,
    main,
)
from fea3d.core.slicer.settings import SlicerSettings


def write(folder: Path, name: str, **data) -> None:
    folder.mkdir(parents=True, exist_ok=True)
    (folder / f"{name}.json").write_text(json.dumps({"name": name, **data}), encoding="utf-8")


def vendor(root: Path, name: str, version: str) -> Path:
    root.mkdir(parents=True, exist_ok=True)
    (root / f"{name}.json").write_text(json.dumps({"name": name, "version": version}))
    return root / name


@pytest.fixture
def slicer(tmp_path):
    """Two vendors, each with its own fdm_filament_common, a template and user presets."""
    bundled = tmp_path / "app" / "profiles"
    bbl = vendor(bundled, "BBL", "02.08.00.09")
    write(bbl / "filament", "fdm_filament_common", type="filament", instantiation="false",
          nozzle_temperature=["220"], filament_type=["PLA"], fan_max_speed=["100"],
          filament_diameter=["1.75"])  # fmt: skip
    write(bbl / "filament", "fdm_filament_abs", type="filament", inherits="fdm_filament_common",
          instantiation="false", filament_type=["ABS"], nozzle_temperature=["260"])  # fmt: skip
    write(bbl / "filament", "Bambu ABS @base", type="filament", inherits="fdm_filament_abs",
          instantiation="false", fan_max_speed=["40"])  # fmt: skip
    # Per nozzle variant: (standard, high flow) for each filament.
    write(bbl / "filament", "Bambu ABS @BBL P2S", type="filament", inherits="Bambu ABS @base",
          instantiation="true", setting_id="GFSB00",
          filament_extruder_variant=["Direct Drive Standard", "Direct Drive High Flow"],
          nozzle_temperature=["270", "270"], hot_plate_temp=["90", "90"])  # fmt: skip
    write(bbl / "filament", "Generic PLA @BBL P2S", type="filament",
          inherits="fdm_filament_common", instantiation="true",
          filament_extruder_variant=["Direct Drive Standard", "Direct Drive High Flow"],
          nozzle_temperature=["220", "230"], hot_plate_temp=["55", "55"],
          first_x_layer_fan_speed=["40", "40"])  # fmt: skip
    write(bbl / "machine", "fdm_machine_common", type="machine", instantiation="false",
          nozzle_diameter=["0.4"], printer_model="", gcode_flavor="marlin")  # fmt: skip
    write(bbl / "machine", "P2S template machine_start_gcode", instantiation="false",
          machine_start_gcode="G28 ; home")  # fmt: skip
    write(bbl / "machine", "Bambu Lab P2S 0.4 nozzle", type="machine",
          inherits="fdm_machine_common", instantiation="true",
          include=["P2S template machine_start_gcode"], printer_model="Bambu Lab P2S",
          extruder_type=["Direct Drive"], nozzle_volume_type=["Standard"],
          printer_extruder_variant=["Direct Drive Standard", "Direct Drive High Flow"],
          print_extruder_variant=["Direct Drive Standard", "Direct Drive High Flow"])  # fmt: skip
    write(bbl / "process", "fdm_process_common", type="process", instantiation="false",
          layer_height="0.2", wall_loops="2")  # fmt: skip
    write(bbl / "process", "0.20mm Standard @BBL P2S", type="process",
          inherits="fdm_process_common", instantiation="true",
          outer_wall_speed=["200", "500"], sparse_infill_density="15%")  # fmt: skip
    other = vendor(bundled, "Creality", "01.00.00.01")
    write(other / "filament", "fdm_filament_common", type="filament", instantiation="false",
          nozzle_temperature=["200"], filament_type=["PLA"])  # fmt: skip
    write(other / "filament", "Creality PLA", type="filament", inherits="fdm_filament_common",
          instantiation="true", fan_max_speed=["80"])  # fmt: skip
    user = tmp_path / "support" / "user"
    # User presets have no "type": the folder says it.
    write(user / "123" / "filament", "Bambu ABS @BBL P2S - Copy", inherits="Bambu ABS @BBL P2S",
          **{"from": "User"}, hot_plate_temp=["95"])  # fmt: skip
    write(user / "123" / "process", "Fine", inherits="0.20mm Standard @BBL P2S",
          layer_height="0.12")  # fmt: skip
    return load_slicer(bundled, None, user)


def test_inheritance_chain_and_values(slicer):
    resolved = slicer.resolve("filament", "Bambu ABS @BBL P2S")
    assert resolved.chain == (
        "fdm_filament_common",
        "fdm_filament_abs",
        "Bambu ABS @base",
        "Bambu ABS @BBL P2S",
    )
    assert resolved["nozzle_temperature"] == ["270", "270"]  # the child wins
    assert resolved["filament_type"] == ["ABS"]  # from the middle of the chain
    assert resolved["fan_max_speed"] == ["40"]
    assert resolved["filament_diameter"] == ["1.75"]  # from the root
    assert resolved["filament_settings_id"] == "Bambu ABS @BBL P2S"
    for meta in ("inherits", "instantiation", "setting_id", "type", "name"):
        assert meta not in resolved.values


def test_each_vendor_has_its_own_common_preset(slicer):
    creality = slicer.resolve("filament", "Creality PLA")
    assert creality["nozzle_temperature"] == ["200"]
    assert "filament_diameter" not in creality.values  # not Bambu's common preset


def test_templates_are_included(slicer):
    machine = slicer.resolve("machine", "Bambu Lab P2S 0.4 nozzle")
    assert machine["machine_start_gcode"] == "G28 ; home"
    assert machine["printer_settings_id"] == "Bambu Lab P2S 0.4 nozzle"


def test_user_presets(slicer):
    assert slicer.names("filament", user=True) == ["Bambu ABS @BBL P2S - Copy"]
    copy = slicer.resolve("filament", "Bambu ABS @BBL P2S - Copy")
    assert copy["hot_plate_temp"] == ["95"]
    assert copy["nozzle_temperature"] == ["270", "270"]
    assert copy.chain[-2:] == ("Bambu ABS @BBL P2S", "Bambu ABS @BBL P2S - Copy")
    fine = slicer.resolve("process", "Fine")
    assert fine["layer_height"] == "0.12"
    assert fine["wall_loops"] == "2"


def test_only_instantiable_presets_are_listed(slicer):
    names = slicer.names("filament")
    assert "Bambu ABS @BBL P2S" in names
    assert "Bambu ABS @base" not in names
    assert "Bambu ABS @base" in slicer.names("filament", instantiable=False)


def test_broken_chains(tmp_path):
    library = ProfileLibrary()
    folder = tmp_path / "V"
    write(folder / "filament", "a", type="filament", inherits="b")
    write(folder / "filament", "b", type="filament", inherits="a")
    write(folder / "filament", "orphan", type="filament", inherits="gone")
    (folder / "filament" / "broken.json").write_text("{not json")
    library.add_vendor_folder(folder, "V")
    with pytest.raises(ProfileError, match="inherits from itself"):
        library.resolve("filament", "a")
    with pytest.raises(ProfileError, match="inherits 'gone', which is not installed"):
        library.resolve("filament", "orphan")
    with pytest.raises(ProfileError, match="no process preset named 'x'"):
        library.resolve("process", "x")
    assert any("broken.json" in w for w in library.warnings)


def test_the_newer_downloaded_copy_wins(tmp_path):
    bundled, downloaded = tmp_path / "app", tmp_path / "system"
    for root, version, temperature in (
        (bundled, "1.0.0.2", "210"),
        (downloaded, "1.0.0.10", "215"),
    ):
        write(vendor(root, "V", version) / "filament", "P", type="filament",
              nozzle_temperature=[temperature])  # fmt: skip
    assert load_slicer(bundled, downloaded).resolve("filament", "P")["nozzle_temperature"] == [
        "215"
    ]
    # An older download (the app was updated since) does not.
    (downloaded / "V.json").write_text(json.dumps({"name": "V", "version": "1.0.0.1"}))
    assert load_slicer(bundled, downloaded).resolve("filament", "P")["nozzle_temperature"] == [
        "210"
    ]


def test_project_settings_like_a_3mf(slicer):
    values = slicer.project_settings(
        "Bambu Lab P2S 0.4 nozzle",
        "0.20mm Standard @BBL P2S",
        ["Generic PLA @BBL P2S", "Bambu ABS @BBL P2S - Copy"],
    )
    assert values["filament_settings_id"] == ["Generic PLA @BBL P2S", "Bambu ABS @BBL P2S - Copy"]
    # Each slot's per-variant values, one slot after the other.
    assert values["nozzle_temperature"] == ["220", "230", "270", "270"]
    # The copy's hot_plate_temp has a single value: the slot keeps it as written.
    assert values["hot_plate_temp"] == ["55", "55", "95"]
    # Set by one filament only: the other's value is in the slicer's code, so left out.
    assert "first_x_layer_fan_speed" not in values
    assert any("first_x_layer_fan_speed" in w for w in slicer.warnings)
    # The settings module resolves them like a real project.
    settings = SlicerSettings(values)
    assert settings.variant == "Direct Drive Standard"
    resolved = settings.resolved()
    assert resolved["outer_wall_speed"] == "200"
    assert resolved["nozzle_temperature"] == ["220", "270"]
    assert settings.for_filament(2)["nozzle_temperature"] == "270"


def test_command_line(slicer, monkeypatch, capsys):
    monkeypatch.setattr("fea3d.core.slicer.profiles.installed_libraries", lambda: {"bambu": slicer})
    assert main(["--user"]) == 0
    assert capsys.readouterr().out.split("\n")[0] == "Bambu ABS @BBL P2S - Copy"
    assert main(["Bambu ABS @BBL P2S - Copy", "--key", "hot_plate_temp"]) == 0
    out = capsys.readouterr().out
    assert out.startswith("fdm_filament_common -> fdm_filament_abs")
    assert 'hot_plate_temp = ["95"]' in out
    assert main(["nothing"]) == 1
    assert main(["--slicer", "orca"]) == 1


# ----- the slicers installed on this Mac -----

INSTALLED = installed_libraries()
SAMPLE = Path(__file__).parents[3] / "amostras" / "travel_case.3mf"


@pytest.mark.skipif(not INSTALLED, reason="no Bambu Studio or Orca Slicer installed")
@pytest.mark.parametrize("slicer_name", sorted(INSTALLED))
def test_every_installed_preset_resolves(slicer_name):
    """'Any profile works': every preset of the installed slicers, system and user."""
    library = INSTALLED[slicer_name]
    count = 0
    for kind in KINDS:
        for name in library.names(kind):
            resolved = library.resolve(kind, name)
            assert resolved.chain[-1] == name
            count += 1
    assert count > 500


def _same(a, b) -> bool:
    """Equal as the slicer means them: "8.0" is 8, "100" is "100%", "0x0" is "0X0"."""
    if isinstance(a, list) or isinstance(b, list):
        a = a if isinstance(a, list) else [a]
        b = b if isinstance(b, list) else [b]
        if len(a) == 1 and len(b) > 1:  # one value for every slot
            a = a * len(b)
        return len(a) == len(b) and all(_same(x, y) for x, y in zip(a, b, strict=True))
    a, b = (str(v).strip().lower().rstrip("%").replace(",", "x") for v in (a, b))
    try:
        return float(a) == float(b)
    except ValueError:
        return a == b


@pytest.mark.skipif(
    "bambu" not in INSTALLED or not SAMPLE.exists(), reason="no Bambu Studio or no sample"
)
def test_system_presets_give_the_settings_of_a_real_project():
    """The presets named in a Bambu Studio project, resolved here, give the values the
    project holds, except the ones the user changed (different_settings_to_system)."""
    project = json.loads(zipfile.ZipFile(SAMPLE).read("Metadata/project_settings.config"))
    library = INSTALLED["bambu"]
    # Bambu Studio updates its system presets (G-code templates, filament values) with
    # each release. A project keeps the values of the release that saved it, so only
    # presets of that same release can give them back.
    saved = tuple(int(n) for n in project["version"].split("."))
    installed = library.vendor_versions.get("BBL", (0,))
    if installed[:2] != saved[:2]:
        pytest.skip(
            f"the sample was saved by Bambu Studio {project['version']}, the presets here are "
            f"{'.'.join(f'{n:02d}' for n in installed)}: save amostras/travel_case.3mf again "
            "in the installed Bambu Studio"
        )
    values = library.project_settings(
        project["printer_settings_id"],
        project["print_settings_id"],
        project["filament_settings_id"],
    )
    changed = {k for text in project["different_settings_to_system"] for k in text.split(";")}
    compared = [k for k in values if k in project and k not in changed]
    assert len(compared) > 350
    wrong = {k: (values[k], project[k]) for k in compared if not _same(values[k], project[k])}
    assert not wrong
