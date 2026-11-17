"""Projects save to YAML and read back equal; files with wrong units are refused."""

import math

import pytest
import yaml
from pydantic import ValidationError

from fea3d.core.schemas import Project
from fea3d.core.yaml_io import from_yaml, load_yaml, save_yaml, to_yaml


@pytest.fixture
def example(example_project_path) -> Project:
    return load_yaml(Project, example_project_path)


def test_example_is_read_in_internal_units(example):
    assert math.isclose(example.material.elasticity.E1, 3200)  # 3.2 GPa
    assert example.material.density == pytest.approx(1.24e-9)  # 1.24 g/cm^3
    assert example.material.interlayer_bond_factor == pytest.approx(0.85)  # 85 %
    assert example.print_settings.nozzle_temperature == pytest.approx(220)
    assert example.load_cases[0].loads[0].force == pytest.approx((0, 0, -200))  # -0.2 kN
    assert example.load_cases[1].loads[0].pressure == pytest.approx(0.0015)  # 1.5 kPa


def test_save_and_reload_gives_an_equal_project(example, tmp_path):
    path = tmp_path / "project.yaml"
    save_yaml(example, path)
    assert load_yaml(Project, path) == example


def test_saved_file_is_stable(example):
    text = to_yaml(example)
    assert to_yaml(from_yaml(Project, text)) == text


def test_saved_file_uses_internal_units(example):
    data = yaml.safe_load(to_yaml(example))
    assert data["material"]["elasticity"]["E1"] == "3200 MPa"
    assert data["load_cases"][0]["loads"][0]["force"] == ["0 N", "0 N", "-200 N"]
    assert data["print_settings"]["infill_density"] == 0.2


@pytest.mark.parametrize(
    ("path", "value", "message"),
    [
        (("material", "elasticity", "E1"), "3.2 kN", "is not a stress"),
        (("material", "elasticity", "E1"), 3200, "missing unit"),
        (("material", "density"), "1.24 g", "is not a density"),
        (("print_settings", "layer_height"), "0.2", "missing unit"),
        (("print_settings", "layer_height"), "0.2 mmm", "unknown unit"),
        (("print_settings", "nozzle_temperature"), "220", "missing unit"),
        (("print_settings", "infill_density"), "20 deg", "not accepted"),
        (("analysis", "allowable_deflection"), "0.5 MPa", "is not a length"),
    ],
)
def test_wrong_units_in_a_file_are_refused(example_project_data, path, value, message):
    target = example_project_data
    for key in path[:-1]:
        target = target[key]
    target[path[-1]] = value
    with pytest.raises(ValidationError, match=message):
        from_yaml(Project, yaml.safe_dump(example_project_data, allow_unicode=True))


def test_wrong_unit_inside_a_vector_is_refused(example_project_data):
    example_project_data["load_cases"][0]["loads"][0]["force"] = ["0 N", "0 N", "-200 mm"]
    with pytest.raises(ValidationError, match="is not a force"):
        from_yaml(Project, yaml.safe_dump(example_project_data, allow_unicode=True))


def test_unknown_keys_are_refused(example_project_data):
    example_project_data["print_settings"]["layer_hieght"] = "0.2 mm"
    with pytest.raises(ValidationError, match="layer_hieght"):
        from_yaml(Project, yaml.safe_dump(example_project_data, allow_unicode=True))


def test_unknown_schema_version_is_refused(example_project_data):
    example_project_data["schema_version"] = 2
    with pytest.raises(ValidationError, match="schema_version"):
        from_yaml(Project, yaml.safe_dump(example_project_data, allow_unicode=True))
