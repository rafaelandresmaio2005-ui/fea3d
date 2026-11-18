"""The YAML material library: default materials, user files, errors and the command."""

from pathlib import Path

import pytest

from fea3d.core.materials.elasticity import stability_problems
from fea3d.core.materials.library import (
    DEFAULT_LIBRARY,
    MaterialError,
    load_library,
    main,
    read_material_file,
)
from fea3d.core.schemas import ModelType, Project
from fea3d.core.yaml_io import from_yaml, load_yaml, to_yaml

EXAMPLES = Path(__file__).resolve().parents[3] / "examples"

USER_PLA = """
materials:
  - id: pla
    name: PLA calibrated by me
    model_type: linear_orthotropic
    calibrated: true
    density: 1.24 g/cm^3
    elasticity: {E1: 3.4 GPa, E2: 3.0 GPa, E3: 2.7 GPa, G12: 1.2 GPa, G13: 1.1 GPa,
                 G23: 1.0 GPa, nu12: 0.33, nu13: 0.32, nu23: 0.35}
    strength: {Xt: 55 MPa, Xc: 70 MPa, Yt: 40 MPa, Yc: 60 MPa, Zt: 28 MPa, Zc: 55 MPa,
               R: 20 MPa, S: 20 MPa, T: 25 MPa}
"""


def write(tmp_path, text: str, name: str = "mine.yaml") -> Path:
    path = tmp_path / name
    path.write_text(text, encoding="utf-8")
    return path


def test_default_library():
    library = load_library()
    assert library.ids == ["pla", "petg", "abs", "asa", "tpu_95a"]
    assert library.uncalibrated == library.ids
    assert library["pla"].model_type is ModelType.LINEAR_ORTHOTROPIC
    assert library["petg"].model_type is ModelType.ELASTOPLASTIC
    assert library["petg"].plasticity is not None
    assert library["abs"].model_type is ModelType.LINEAR_ORTHOTROPIC
    assert library["asa"].model_type is ModelType.LINEAR_ORTHOTROPIC
    assert library["tpu_95a"].model_type is ModelType.HYPERELASTIC
    assert library["tpu_95a"].hyperelasticity.shore_a == 95
    assert library.source("pla") == DEFAULT_LIBRARY


def test_every_default_material_is_stable_and_not_calibrated():
    for material in load_library():
        assert stability_problems(material.elasticity) == []
        assert not material.calibrated
        assert "not calibrated" in material.name
        # Printed parts are weaker across layers than along the bead.
        assert material.elasticity.E3 < material.elasticity.E1
        assert material.strength.Zt < material.strength.Xt


def test_units_are_converted():
    pla = load_library()["pla"]
    assert pla.elasticity.E1 == pytest.approx(3200)  # MPa
    assert pla.density == pytest.approx(1.24e-9)  # t/mm^3
    assert pla.interlayer_bond_factor == pytest.approx(0.85)


def test_example_project_uses_the_library_pla():
    project = load_yaml(Project, EXAMPLES / "bracket_project.yaml")
    library_pla = load_library()["pla"]
    assert project.material.elasticity == library_pla.elasticity
    assert project.material.strength == library_pla.strength


def test_materials_survive_a_round_trip():
    for material in load_library():
        assert from_yaml(type(material), to_yaml(material)) == material


def test_user_file_overrides_and_adds(tmp_path):
    extra = USER_PLA.replace("id: pla", "id: pla_silk").replace("calibrated by me", "silk")
    user = write(tmp_path, USER_PLA + extra.split("materials:")[1])
    library = load_library(user)
    assert len(library) == 6
    assert library["pla"].calibrated
    assert library["pla"].elasticity.E1 == pytest.approx(3400)
    assert library.source("pla") == user
    assert library.source("petg") == DEFAULT_LIBRARY
    assert "pla_silk" in library
    assert "pla" not in library.uncalibrated


def test_only_user_files(tmp_path):
    library = load_library(write(tmp_path, USER_PLA), include_default=False)
    assert library.ids == ["pla"]


def test_unknown_material():
    with pytest.raises(KeyError, match="no material 'nylon' \\(known: pla, petg"):
        load_library()["nylon"]


@pytest.mark.parametrize(
    ("text", "message"),
    [
        (USER_PLA + USER_PLA.split("materials:")[1], "duplicate material names: pla"),
        (USER_PLA.replace("3.4 GPa", "3400"), "unit"),
        (USER_PLA.replace("nu23: 0.35", "nu23: 0.35, nu32: 0.3"), "nu32"),
        ("materials: [", "not valid YAML"),
        (
            USER_PLA.replace("nu12: 0.33, nu13: 0.32", "nu12: 0.6, nu13: 0.6").replace(
                "nu23: 0.35", "nu23: 0.6"
            ),
            "material 'pla' is not stable: ",
        ),
    ],
    ids=["duplicate", "no unit", "unknown key", "bad yaml", "unstable"],
)
def test_bad_files(tmp_path, text, message):
    path = write(tmp_path, text)
    with pytest.raises(MaterialError, match=message) as error:
        read_material_file(path)
    assert str(path) in str(error.value)


def test_missing_file(tmp_path):
    with pytest.raises(MaterialError, match="cannot be read"):
        load_library(tmp_path / "none.yaml")


def test_command(tmp_path, capsys):
    assert main([]) == 0
    out = capsys.readouterr().out
    assert out.startswith("pla: PLA (generic, not calibrated)\n")
    assert "  model elastoplastic, NOT calibrated, from materials.yaml" in out
    assert "smallest eigenvalue" in out
    assert out.rstrip().endswith(
        "5 of 5 materials are not calibrated; their results are only a first estimate"
    )
    assert main([str(write(tmp_path, USER_PLA))]) == 0
    out = capsys.readouterr().out
    assert "model linear_orthotropic, calibrated, from mine.yaml" in out
    assert "4 of 6" not in out
    assert "4 of 5 materials" in out
    assert main([str(tmp_path / "none.yaml")]) == 1
    assert "cannot be read" in capsys.readouterr().err
