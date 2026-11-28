"""Numerical regression across the pipeline (pedido 31, MVP2 milestone).

Each case computes a few numbers that summarise one stage, and compares them with the
values kept in ``golden.yaml``: a change in the physics, the solver or a default shows
up here as a number that moved, even when every unit test still passes.

Tolerances follow how repeatable each stage is: the deterministic solvers and meshes
(structured, gmsh) to 1e-6, the RVE to 1e-6, the full N1 pipeline (fTetWild meshes are
not exactly repeatable) to a few per cent.

After a deliberate change, regenerate the values and review the diff::

    FEA3D_UPDATE_GOLDEN=1 pytest tests/regression
"""

import os
from pathlib import Path

import numpy as np
import pytest
import yaml

GOLDEN = Path(__file__).with_name("golden.yaml")
UPDATE = os.environ.get("FEA3D_UPDATE_GOLDEN") == "1"
_computed: dict[str, dict[str, float]] = {}


def golden() -> dict:
    return yaml.safe_load(GOLDEN.read_text("utf-8")) if GOLDEN.exists() else {}


def check(case: str, values: dict[str, float], rel: float) -> None:
    values = {k: float(v) for k, v in values.items()}
    if UPDATE:
        data = golden()
        data[case] = {"rel": rel, **values}
        GOLDEN.write_text(yaml.safe_dump(data, sort_keys=True), encoding="utf-8")
        return
    expected = golden().get(case)
    assert expected is not None, f"no golden values for {case}: run with FEA3D_UPDATE_GOLDEN=1"
    for key, value in values.items():
        assert value == pytest.approx(expected[key], rel=expected.get("rel", rel), abs=1e-12), (
            f"{case}.{key}: {value!r}, was {expected[key]!r}"
        )


def test_cantilever_beam():
    from fea3d.core.verification.cantilever import (
        EXAMPLE_PLA,
        CantileverCase,
        analytical_tip_deflection,
        static_solver_tip_deflection,
    )

    case = CantileverCase(EXAMPLE_PLA)
    check(
        "cantilever",
        {
            "analytical": analytical_tip_deflection(case),
            "p2_solver": static_solver_tip_deflection(case, 4, order=2),
        },
        rel=1e-6,
    )


def test_plate_with_hole_and_thick_cylinder():
    pytest.importorskip("gmsh")
    from fea3d.core.verification.cases import plate_with_hole, thick_cylinder

    rows = [plate_with_hole(size_hole=0.8, size_far=6.0), *thick_cylinder(size=2.0)]
    check("analytical_cases", {f"{r.case} {r.quantity}": r.computed for r in rows}, rel=1e-6)


def test_n2_bar_against_n1():
    from fea3d.core.verification.n2_beam import compare

    rows = compare()
    values = {}
    for row in rows:
        values[f"{row.load} n1"] = row.n1
        values[f"{row.load} n2"] = row.n2
        values[f"{row.load} voxels"] = row.voxels
    check("n2_bar", values, rel=1e-6)


def test_rve_gyroid():
    from fea3d.core.homogenization.rve import effective_stiffness
    from fea3d.core.materials.elasticity import stiffness_matrix
    from fea3d.core.verification.cantilever import EXAMPLE_PLA

    result = effective_stiffness("gyroid", 0.3, stiffness_matrix(EXAMPLE_PLA), 2.0)
    S = result.compliance
    check(
        "rve_gyroid_30",
        {"density": result.density, "Ex": 1 / S[0, 0], "Ez": 1 / S[2, 2], "Gxz": 1 / S[4, 4]},
        rel=1e-6,
    )


def test_tsai_wu_safety_factor():
    from fea3d.core.failure.tsai_wu import TsaiWu
    from fea3d.core.materials.library import load_library

    pla = load_library()["pla"]
    criterion = TsaiWu.from_strength(pla.strength, pla.interlayer_bond_factor)
    stresses = np.array(
        [[20.0, 0, 0, 0, 0, 0], [0, 0, 8.0, 0, 0, 0], [5.0, 3.0, 4.0, 2.0, 3.0, 1.0]]
    )
    sf = criterion.safety_factor(stresses)
    check("tsai_wu_pla", {f"state {k}": v for k, v in enumerate(sf)}, rel=1e-9)


@pytest.mark.slow
def test_n1_pipeline_on_the_test_box(tmp_path, monkeypatch, make_bambu_3mf):  # noqa: F811
    """The whole N1 chain: 3MF, regions, mesh, RVE, solve, Tsai-Wu, mass."""
    from fea3d.compute.pipeline import AnalysisRequest, run_analysis

    from ..compute.test_executor import load_case_for

    monkeypatch.setenv("FEA3D_CACHE", str(tmp_path / "cache"))
    project = make_bambu_3mf()
    request = AnalysisRequest(
        project_3mf=str(project),
        object="2",
        load_case=load_case_for(project),
        edge_length=2.0,
        rve_voxels_per_line=1.5,
    )
    output = run_analysis(request, tmp_path / "out")
    summary = yaml.safe_load(output.summary_file.read_text())
    check(
        "n1_box",
        {"max_displacement_mm": summary["max_displacement_mm"], "mass_g": summary["mass_g"]},
        rel=0.05,
    )
    # The safety factor comes from the most stressed element, at a corner of the clamp:
    # it moves with the (not exactly repeatable) mesh by up to ~20 %.
    check("n1_box_safety", {"nominal": summary["safety_factor"]["nominal"]}, rel=0.3)
    assert summary["equilibrium_error"] < 1e-8


from ..core.slicer.conftest import make_bambu_3mf  # noqa: E402, F401 (fixture)
