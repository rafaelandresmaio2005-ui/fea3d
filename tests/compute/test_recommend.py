"""The recommendation engine (pedido 27): sampling, response surface, optimisation."""

import numpy as np
import pytest
import yaml

from fea3d.compute.executor import JobState
from fea3d.compute.recommend import (
    DEFAULT_SPACE,
    Goal,
    Parameter,
    RecommendationJob,
    ResponseSurface,
    Sample,
    latin_hypercube,
    optimise,
    read_recommendation,
    settings_of,
    terms,
)

from ..core.slicer.conftest import make_bambu_3mf  # noqa: F401 (fixture)
from .test_executor import request_for  # noqa: F401 (fixture)


def test_latin_hypercube_has_one_point_per_slice():
    X = latin_hypercube(8, 3, seed=1)
    assert X.shape == (8, 3)
    for column in X.T:
        assert sorted(np.floor(column * 8).astype(int)) == list(range(8))


def test_settings_as_the_slicer_writes_them():
    walls, infill, _shells = DEFAULT_SPACE
    values = settings_of(DEFAULT_SPACE, [0.0, 0.5, 1.0])
    assert values == {
        "wall_loops": "1",
        "sparse_infill_density": "32.5%",
        "top_shell_layers": "8",
        "bottom_shell_layers": "8",
    }
    assert walls.value(0.55) == 4.0
    assert infill.unit(60) == 1.0


def test_a_quadratic_is_fitted_exactly():
    X = latin_hypercube(20, 2, seed=3)
    y = 1 + 2 * X[:, 0] - X[:, 1] + 0.5 * X[:, 0] * X[:, 1] + 3 * X[:, 1] ** 2
    surface = ResponseSurface.fit(X, y)
    assert surface.r2 == pytest.approx(1.0, abs=1e-9)
    assert surface(np.array([[0.3, 0.7]]))[0] == pytest.approx(
        1 + 0.6 - 0.7 + 0.5 * 0.21 + 3 * 0.49, abs=1e-4
    )
    positive = ResponseSurface.fit(X, np.exp(y), log=True)
    assert positive(X[:1])[0] == pytest.approx(np.exp(y[0]), rel=1e-6)


def fake_samples(space, n=20):
    """A part whose SF grows with walls and infill, and whose mass too."""
    samples = []
    for units in latin_hypercube(n, len(space), seed=5):
        walls, infill, shells = (p.value(u) for p, u in zip(space, units, strict=True))
        units = [p.unit(v) for p, v in zip(space, (walls, infill, shells), strict=True)]
        sf = 0.5 * walls + 0.05 * infill + 0.1 * shells
        mass = 2 * walls + 0.1 * infill + 0.5 * shells
        samples.append(Sample(settings_of(space, units), list(units), sf, 1 / sf, mass))
    return samples


def test_optimisation_picks_the_lightest_that_is_strong_enough():
    space = DEFAULT_SPACE
    picks, quality = optimise(space, fake_samples(space), Goal(safety_factor=3.0), count=3)
    assert len(picks) == 3
    assert quality["mass_r2"] > 0.999
    masses = [p["predicted"]["mass_g"] for p in picks]
    assert masses == sorted(masses)
    for pick in picks:
        assert pick["predicted"]["safety_factor"] >= 3.0
    best = picks[0]["values"]
    # Per unit of strength, infill is the cheapest here (0.05 SF per 0.1 g); one wall,
    # two shells, and infill up to the goal.
    assert best["walls"] == 1
    assert best["shells"] == 2
    assert 0.5 + 0.05 * best["infill"] + 0.2 >= 3.0
    # A goal nothing reaches gives no pick; too few samples is an error.
    assert optimise(space, fake_samples(space), Goal(safety_factor=100.0))[0] == []
    with pytest.raises(ValueError, match="too few"):
        optimise(space, fake_samples(space, terms(3) - 1), Goal())


def test_a_deflection_limit_is_respected():
    space = DEFAULT_SPACE
    picks, _ = optimise(space, fake_samples(space), Goal(1.0, max_deflection=0.25), count=1)
    assert picks[0]["predicted"]["max_displacement_mm"] <= 0.25 + 1e-9


def test_recommendation_end_to_end(request_for, tmp_path):  # noqa: F811
    space = (
        Parameter("walls", ("wall_loops",), 1, 4),
        Parameter("infill", ("sparse_infill_density",), 10, 50, integer=False, percent=True),
    )
    job = RecommendationJob(
        request_for(), tmp_path / "rec", Goal(safety_factor=1.0), samples=8, confirm=2, space=space
    )
    job.start()
    assert job.wait(timeout=900) is JobState.DONE, job.error
    data = read_recommendation(tmp_path / "rec")
    assert len(data["samples"]) == 8
    assert all(s["error"] is None for s in data["samples"])
    assert all(s["mass"] > 0 for s in data["samples"])
    assert data["recommended"], data
    pick = data["recommended"][0]
    assert pick["confirmed"]["safety_factor"] > 0
    summary = yaml.safe_load((tmp_path / "rec" / pick["folder"] / "results.yaml").read_text())
    assert summary["settings"]["wall_loops"] == pick["settings"]["wall_loops"]
    # More walls and infill: more plastic.
    samples = data["samples"]
    light = min(samples, key=lambda s: s["mass"])
    heavy = max(samples, key=lambda s: s["mass"])
    assert float(light["settings"]["sparse_infill_density"].rstrip("%")) <= float(
        heavy["settings"]["sparse_infill_density"].rstrip("%")
    ) or int(light["settings"]["wall_loops"]) <= int(heavy["settings"]["wall_loops"])
