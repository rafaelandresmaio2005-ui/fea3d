"""Calibration from tests (pedido 36), service conditions (37), SF interval (38)."""

import pytest

from fea3d.core.failure.tsai_wu import safety_range
from fea3d.core.materials.calibration import (
    at_service,
    calibrate,
    save_user_material,
    service_factors,
    strength_cov,
)
from fea3d.core.materials.library import load_library
from fea3d.core.schemas.material import ReductionFactors
from fea3d.lab.analysis import TestResult


def results(moduli, strengths):
    return [
        TestResult(f"s{k}", m, s, 0.02, 100)
        for k, (m, s) in enumerate(zip(moduli, strengths, strict=True))
    ]


TESTS = {
    "1": results([3300, 3400, 3350, 3250, 3300], [52, 50, 51, 49, 53]),
    "2": results([2950, 3000, 2900], [41, 40, 42]),
    "3": results([2500, 2550, 2450], [22, 26, 24]),
}


def test_calibrated_material_takes_the_tests(tmp_path):
    pla = load_library()["pla"]
    out = calibrate(
        pla, TESTS, "pla_mine", "My PLA", ReductionFactors(long_term=0.8), source="bench"
    )
    assert out.calibrated
    assert out.elasticity.E1 == pytest.approx(3320)
    assert out.elasticity.E3 == pytest.approx(2500)
    z = out.calibration.measured["Zt"]
    assert z.count == 3
    assert z.characteristic == pytest.approx(24 - 3.37 * 2.0)
    assert out.strength.Zt == pytest.approx(0.8 * (24 - 3.37 * 2.0))
    assert out.strength.Xc == pla.strength.Xc  # not measured: kept
    assert strength_cov(out) == pytest.approx(2.0 / 24)
    path = save_user_material(out, tmp_path / "materials.yaml")
    again = load_library(path)
    assert again["pla_mine"].calibrated
    assert again["pla_mine"].calibration.measured["E1"].mean == pytest.approx(3320)
    save_user_material(out.model_copy(update={"name": "Mine 2"}), path)
    assert load_library(path)["pla_mine"].name == "Mine 2"  # replaced, not repeated


def test_two_directions_or_few_specimens_stay_uncalibrated():
    pla = load_library()["pla"]
    assert not calibrate(pla, {"1": TESTS["1"]}, "a", "A").calibrated
    few = {"1": TESTS["1"], "2": TESTS["2"], "3": TESTS["3"][:2]}
    out = calibrate(pla, few, "b", "B")
    assert not out.calibrated
    assert out.strength.Zt == pytest.approx(24.0)  # the mean, without a fractile


def test_service_temperature_and_humidity():
    pla = load_library()["pla"]
    assert service_factors(pla, 23.0, 0.0) == (1.0, 1.0)
    stiffness, _ = service_factors(pla, 45.0, 0.0)
    assert stiffness == pytest.approx((0.92 + 0.75) / 2)
    hot = at_service(pla, 55.0, 85.0)
    assert hot.elasticity.E1 == pytest.approx(pla.elasticity.E1 * 0.5 * 0.97)
    assert hot.strength.Zt == pytest.approx(pla.strength.Zt * 0.45 * 0.95)
    assert at_service(pla) is pla
    assert pla.service.provisional


def test_safety_interval_from_the_measured_spread():
    assert safety_range(2.0, False) == pytest.approx((1.4, 2.0, 2.6))
    assert safety_range(2.0, True) == pytest.approx((1.8, 2.0, 2.2))
    assert safety_range(2.0, True, cov=0.1) == pytest.approx((2 * (1 - 0.1645), 2, 2 * 1.1645))
    assert safety_range(2.0, True, cov=0.01) == pytest.approx((1.8, 2.0, 2.2))  # model floor
