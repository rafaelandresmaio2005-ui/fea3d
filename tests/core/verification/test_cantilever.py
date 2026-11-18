"""Prototype 1: the orthotropic cantilever converges to the analytical solution."""

from itertools import pairwise

import pytest

from fea3d.core.verification.cantilever import (
    EXAMPLE_PLA,
    CantileverCase,
    analytical_tip_deflection,
    convergence_study,
    fe_tip_deflection,
)

CASE = CantileverCase(EXAMPLE_PLA)


def test_analytical_tip_deflection():
    # 100 x 10 x 10 mm, 100 N: bending 12.5 mm (E1 = 3200 MPa) + shear 0.12 mm (G13 = 1000 MPa)
    assert analytical_tip_deflection(CASE) == pytest.approx(12.5 + 0.12)


@pytest.mark.parametrize(("order", "divisions"), [(1, (1, 2, 4)), (2, (1, 2, 3))])
def test_error_decreases_with_refinement(order, divisions):
    errors = [p.relative_error for p in convergence_study(CASE, divisions, order)]
    assert all(fine < coarse for coarse, fine in pairwise(errors)), errors


def test_quadratic_elements_reach_the_beam_solution():
    point = fe_tip_deflection(CASE, divisions=3, order=2)
    assert point.relative_error < 0.015


def test_remaining_error_is_an_end_effect_that_fades_with_slenderness():
    # The 3D clamp stops the Poisson contraction at the wall; beam theory ignores it.
    # The difference scales with height / length, so a beam twice as long halves it.
    short = fe_tip_deflection(CantileverCase(EXAMPLE_PLA, length=50), divisions=2, order=2)
    long = fe_tip_deflection(CantileverCase(EXAMPLE_PLA, length=100), divisions=2, order=2)
    assert long.relative_error < 0.65 * short.relative_error


def test_bending_follows_E1_not_E2_or_E3():
    base = fe_tip_deflection(CASE, divisions=2, order=2).tip_deflection
    stiff_1 = EXAMPLE_PLA.model_copy(update={"E1": 2 * EXAMPLE_PLA.E1})
    stiff_23 = EXAMPLE_PLA.model_copy(
        update={"E2": 1.2 * EXAMPLE_PLA.E2, "E3": 1.2 * EXAMPLE_PLA.E3}
    )
    with_stiff_1 = fe_tip_deflection(CantileverCase(stiff_1), 2, 2).tip_deflection
    with_stiff_23 = fe_tip_deflection(CantileverCase(stiff_23), 2, 2).tip_deflection
    assert with_stiff_1 == pytest.approx(base / 2, rel=0.03)
    assert with_stiff_23 == pytest.approx(base, rel=0.01)


@pytest.mark.parametrize(("divisions", "order"), [(0, 2), (2, 3)])
def test_invalid_arguments(divisions, order):
    with pytest.raises(ValueError, match="must be"):
        fe_tip_deflection(CASE, divisions, order)
