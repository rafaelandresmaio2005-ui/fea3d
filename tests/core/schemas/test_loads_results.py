"""Load cases, results and the consistency rules of the project."""

import pytest
from pydantic import ValidationError

from fea3d.core.schemas import (
    FixedSupport,
    ForceLoad,
    LoadCase,
    LoadCaseResult,
    PressureLoad,
    Project,
    Results,
    SafetyFactorRange,
    SlidingSupport,
)


def test_load_case_reads_loads_by_type():
    case = LoadCase.model_validate(
        {
            "name": "Case",
            "supports": [
                {"type": "fixed", "name": "Base", "faces": [0, 1]},
                {"type": "sliding", "name": "Side", "faces": [2]},
            ],
            "loads": [
                {"type": "force", "name": "Push", "faces": [3], "force": [0, 0, -10]},
                {"type": "pressure", "name": "Press", "faces": [4], "pressure": 0.1},
            ],
        }
    )
    assert [type(s) for s in case.supports] == [FixedSupport, SlidingSupport]
    assert [type(load) for load in case.loads] == [ForceLoad, PressureLoad]


@pytest.mark.parametrize(
    "load",
    [
        {"type": "moment", "name": "M", "faces": [3], "force": [0, 0, 1]},
        {"type": "force", "name": "F", "faces": [], "force": [0, 0, 1]},
        {"type": "force", "name": "F", "faces": [-1], "force": [0, 0, 1]},
        {"type": "force", "name": "F", "faces": [3], "force": [0, 1]},
        {"type": "force", "name": "F", "faces": [3], "pressure": 1},
    ],
)
def test_invalid_loads(load):
    with pytest.raises(ValidationError):
        LoadCase.model_validate({"name": "Case", "loads": [load]})


def test_names_in_a_load_case_are_unique():
    with pytest.raises(ValidationError, match="duplicate load, support or bolt names: Base"):
        LoadCase(
            name="Case",
            supports=(FixedSupport(name="Base", faces=(0,)),),
            loads=(ForceLoad(name="Base", faces=(1,), force=(0, 0, 1)),),
        )


@pytest.mark.parametrize(("low", "nominal", "high"), [(1, 2, 3), (2, 2, 2)])
def test_safety_factor_range(low, nominal, high):
    SafetyFactorRange(low=low, nominal=nominal, high=high)


@pytest.mark.parametrize(("low", "nominal", "high"), [(3, 2, 1), (1, 4, 3), (0, 1, 2)])
def test_invalid_safety_factor_range(low, nominal, high):
    with pytest.raises(ValidationError):
        SafetyFactorRange(low=low, nominal=nominal, high=high)


def _result(load_case: str) -> LoadCaseResult:
    return LoadCaseResult(
        load_case=load_case,
        safety_factor=SafetyFactorRange(low=1, nominal=2, high=3),
        max_displacement=0.1,
        max_von_mises=10,
    )


def test_results_need_unique_load_cases():
    with pytest.raises(ValidationError, match="duplicate load case result names"):
        Results(level="N1", load_cases=(_result("A"), _result("A")))


def test_project_load_case_names_are_unique(example_project_data):
    example_project_data["load_cases"][1]["name"] = example_project_data["load_cases"][0]["name"]
    with pytest.raises(ValidationError, match="duplicate load case names"):
        Project.model_validate(example_project_data)


def test_project_results_refer_to_existing_load_cases(example_project_data):
    example_project_data["results"]["load_cases"][1]["load_case"] = "Snow"
    with pytest.raises(ValidationError, match="results for unknown load cases: Snow"):
        Project.model_validate(example_project_data)


def test_project_needs_a_load_case(example_project_data):
    example_project_data["load_cases"] = []
    with pytest.raises(ValidationError, match="load_cases"):
        Project.model_validate(example_project_data)


def test_fixed_support_axes():
    from fea3d.core.schemas.loads import FixedSupport

    assert FixedSupport(name="base", faces=(1,)).axes == (True, True, True)
    assert FixedSupport(name="base", faces=(1,), axes=(True, False, True)).axes == (
        True,
        False,
        True,
    )
    with pytest.raises(ValueError, match="holds no axis"):
        FixedSupport(name="base", faces=(1,), axes=(False, False, False))
