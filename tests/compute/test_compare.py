"""Six orientations of the same analysis (pedido 20) and the MVP1 test from 3MF to results."""

import time

import numpy as np
import pytest
import yaml

from fea3d.compute.compare import (
    ORIENTATIONS,
    ComparisonJob,
    ComparisonRow,
    read_comparison,
    write_comparison,
)
from fea3d.compute.executor import JobState
from fea3d.compute.pipeline import AnalysisRequest

from ..core.slicer.conftest import make_bambu_3mf  # noqa: F401 (fixture)
from .test_executor import load_case_for


@pytest.fixture
def request_(make_bambu_3mf, monkeypatch, tmp_path):  # noqa: F811
    monkeypatch.setenv("FEA3D_CACHE", str(tmp_path / "cache"))
    project = make_bambu_3mf()
    return AnalysisRequest(
        project_3mf=str(project),
        object="2",
        load_case=load_case_for(project),
        edge_length=2.0,
        rve_voxels_per_line=1.5,
    )


def test_six_orientations_put_each_face_down():
    assert len(ORIENTATIONS) == 6
    from fea3d.compute.pipeline import rotation_matrix
    from fea3d.core.schemas.printing import Orientation

    down = set()
    for rx, ry, rz in ORIENTATIONS.values():
        R = rotation_matrix(Orientation(rx=rx, ry=ry, rz=rz))
        # The part's own axis that ends up pointing down.
        axis = R.T @ np.array([0, 0, -1.0])
        down.add(tuple(np.round(axis).astype(int)))
    assert down == {(0, 0, -1), (0, 0, 1), (0, 1, 0), (0, -1, 0), (-1, 0, 0), (1, 0, 0)}


def test_mvp1_from_the_3mf_to_six_results(request_, tmp_path):
    """Pedido 20 / MVP1: a project 3MF, a load case, six complete analyses side by side."""
    destination = tmp_path / "orientations"
    job = ComparisonJob(request_, destination)
    job.start()
    fractions = []
    deadline = time.monotonic() + 600
    while job.state is JobState.RUNNING:
        fractions += [e.fraction for e in job.poll() if e.kind == "progress"]
        assert time.monotonic() < deadline
        time.sleep(0.1)
    assert job.state is JobState.DONE
    assert fractions == sorted(fractions)  # one progress for the whole comparison
    assert fractions[-1] == pytest.approx(1.0)
    rows = read_comparison(destination)
    assert [r.orientation for r in rows] == list(ORIENTATIONS)
    for row in rows:
        assert row.error is None
        assert (row.folder / "results.yaml").exists()
        assert (row.folder / "fields.vtu").exists()
        low, nominal, high = row.safety_factor
        assert 0 < low < nominal < high
        assert row.max_displacement > 0
        summary = yaml.safe_load((row.folder / "results.yaml").read_text())
        assert summary["equilibrium_error"] < 1e-8
    # The orientation changes the layers, so the safety factor changes with it.
    nominal = [r.safety_factor[1] for r in rows]
    assert max(nominal) / min(nominal) > 1.05
    best = yaml.safe_load((destination / "comparison.yaml").read_text())["best"]
    assert best == max(rows, key=lambda r: r.nominal).orientation


def test_cancel_a_comparison(request_, tmp_path):
    destination = tmp_path / "orientations"
    job = ComparisonJob(request_, destination)
    job.start()
    time.sleep(1)
    job.cancel()
    assert job.state is JobState.CANCELLED
    assert not destination.exists()
    job.cancel()


def test_comparison_file_round_trip(tmp_path):
    rows = [
        ComparisonRow(
            "as_printed", (0, 0, 0), tmp_path / "as_printed", (1, 2, 3), 0.1, "shear in the layer"
        ),
        ComparisonRow("upside_down", (180, 0, 0), None, None, None, None, error="no"),
    ]
    write_comparison(tmp_path, rows)
    read = read_comparison(tmp_path)
    assert read == rows
    assert yaml.safe_load((tmp_path / "comparison.yaml").read_text())["best"] == "as_printed"


def test_turned_supports_keep_their_axes():
    from fea3d.compute.pipeline import _turned_load_case
    from fea3d.core.schemas.loads import FixedSupport, ForceLoad, LoadCase

    case = LoadCase(
        name="c",
        supports=(FixedSupport(name="s", faces=(0,), axes=(True, False, False)),),
        loads=(ForceLoad(name="f", faces=(1,), force=(0, 0, -10)),),
    )
    quarter_about_y = np.array([[0.0, 0, 1], [0, 1, 0], [-1, 0, 0]])  # x goes to -z
    turned = _turned_load_case(case, quarter_about_y)
    assert turned.supports[0].axes == (False, False, True)
    assert turned.loads[0].force == pytest.approx((-10, 0, 0))
