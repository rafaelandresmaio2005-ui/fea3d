"""Tables of C_eff against density: interpolation, cache on disk and the command."""

import numpy as np
import pytest

from fea3d.core.homogenization.patterns import get_pattern
from fea3d.core.homogenization.tables import (
    InfillTable,
    ResultCache,
    _spd_exp,
    _spd_log,
    build_table,
    default_cache_dir,
    main,
)
from fea3d.core.materials.elasticity import isotropic, stiffness_matrix

BEAD = stiffness_matrix(isotropic(3000, 0.35))


def power_law_table(densities, exponent=1.5):
    """C(rho) = rho^m C0 exactly: what the log-Euclidean interpolation must reproduce."""
    densities = np.array(densities)
    return InfillTable("test", densities, np.array([d**exponent * BEAD for d in densities]))


def test_log_and_exp_are_inverse():
    np.testing.assert_allclose(_spd_exp(_spd_log(BEAD)), BEAD, rtol=1e-12)
    with pytest.raises(ValueError, match="positive definite"):
        _spd_log(-BEAD)


def test_interpolation_reproduces_the_points():
    """Pedido 12's acceptance test, on any table."""
    rng = np.random.default_rng(1)
    densities = np.array([0.05, 0.1, 0.2, 0.4, 0.8])
    stiffness = []
    for d in densities:
        a = rng.normal(size=(6, 6))
        stiffness.append(d * BEAD + 50 * d * (a @ a.T))
    table = InfillTable("random", densities, np.array(stiffness))
    assert table.node_error() < 1e-10
    for d, C in zip(densities, stiffness, strict=True):
        np.testing.assert_allclose(table(d), C, rtol=1e-9, atol=1e-9)


def test_power_laws_are_followed_between_and_beyond_the_points():
    table = power_law_table([0.1, 0.2, 0.4])
    for density in (0.15, 0.3, 0.05, 0.6):
        np.testing.assert_allclose(table(density), density**1.5 * BEAD, rtol=1e-9)
    assert table.leave_one_out()[0.2] < 1e-9
    _, note = table.interpolate(0.6)
    assert note == "density 60.0% is outside the test table (10.0%-40.0%): extrapolated"
    assert table.interpolate(0.3)[1] == ""


def test_interpolated_stiffness_stays_positive_definite():
    a = np.diag([1.0, 1, 1, 1e-4, 1e-4, 1e-4]) * 1000  # very soft in shear
    table = InfillTable("t", np.array([0.1, 0.5]), np.array([a, BEAD]))
    for density in np.linspace(0.1, 0.5, 9):
        assert np.linalg.eigvalsh(table(density)).min() > 0


def test_bad_tables_and_densities():
    with pytest.raises(ValueError, match="at least two"):
        InfillTable("t", np.array([0.1]), np.array([BEAD]))
    with pytest.raises(ValueError, match="increase"):
        InfillTable("t", np.array([0.2, 0.1]), np.array([BEAD, BEAD]))
    with pytest.raises(ValueError, match="density"):
        power_law_table([0.1, 0.2])(0)


def test_cache_round_trip(tmp_path):
    cache = ResultCache(tmp_path)
    calls = []
    table = build_table(
        "grid", BEAD, [0.2, 0.4], cache=cache, voxels_per_line=2, progress=calls.append
    )
    assert len(calls) == 2
    assert len(list(tmp_path.glob("*.npz"))) == 2
    again = build_table(
        "grid", BEAD, [0.2, 0.4], cache=cache, voxels_per_line=2, progress=calls.append
    )
    assert len(calls) == 2  # nothing computed the second time
    np.testing.assert_array_equal(again.stiffness, table.stiffness)
    assert again.results[0].shape == table.results[0].shape
    assert again.results[0].bound_problems() == []


def test_cache_keys_change_with_what_matters():
    grid = get_pattern("grid")
    key = ResultCache.key(grid, 0.2, BEAD, 4)
    assert key != ResultCache.key(grid, 0.3, BEAD, 4)
    assert key != ResultCache.key(grid, 0.2, 2 * BEAD, 4)
    assert key != ResultCache.key(grid, 0.2, BEAD, 6)
    assert key != ResultCache.key(get_pattern("cubic"), 0.2, BEAD, 4)
    assert key == ResultCache.key(grid, 0.2, BEAD.copy(), 4)


def test_damaged_cache_file_is_computed_again(tmp_path):
    cache = ResultCache(tmp_path)
    key = ResultCache.key(get_pattern("grid"), 0.2, BEAD, 2)
    (tmp_path / f"{key}.npz").write_bytes(b"not a zip")
    assert cache.load(key) is None


def test_cache_folder(monkeypatch, tmp_path):
    monkeypatch.setenv("FEA3D_CACHE", str(tmp_path))
    assert default_cache_dir() == tmp_path
    assert ResultCache().folder == tmp_path / "rve"


def test_real_table_from_the_cells(tmp_path):
    table = build_table("rectilinear", BEAD, [0.1, 0.2, 0.4], voxels_per_line=2)
    assert table.node_error() < 1e-10
    loo = table.leave_one_out()
    assert list(loo) == [pytest.approx(table.densities[1])]
    assert next(iter(loo.values())) < 0.2


def test_command(tmp_path, capsys):
    arguments = ["--pattern", "grid", "--densities", "20,40", "--voxels-per-line", "2"]
    assert main([*arguments, "--cache", str(tmp_path)]) == 0
    out = capsys.readouterr()
    assert out.out.startswith("PLA (generic, not calibrated)\ngrid\n")
    assert "interpolation at the computed points: largest error" in out.out
    assert "computed in" in out.err
    assert main([*arguments, "--cache", str(tmp_path)]) == 0
    assert "computed in" not in capsys.readouterr().err  # from the cache
    assert main(["--pattern", "honeycomb"]) == 1
    assert main(["--densities", "20"]) == 1
    assert "at least two densities" in capsys.readouterr().err
