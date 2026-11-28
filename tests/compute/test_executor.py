"""The compute process: a full analysis, errors, and cancelling without leftovers."""

import os
import tempfile
import time
from pathlib import Path

import numpy as np
import pytest
import trimesh
import yaml

from fea3d.compute.executor import ComputeJob, JobState
from fea3d.compute.pipeline import AnalysisRequest, Cancelled, run_analysis, table_densities
from fea3d.core.schemas.loads import FixedSupport, ForceLoad, LoadCase
from fea3d.core.slicer.model3mf import read_3mf

from ..core.slicer.conftest import make_bambu_3mf  # noqa: F401 (fixture)


def group_is_gone(pgid: int, timeout: float = 10.0) -> bool:
    """True once no process of the group is left (exited ones are reaped by the system)."""
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        try:
            os.killpg(pgid, 0)
        except ProcessLookupError:
            return True
        except PermissionError:
            pass  # macOS: only exited processes, not yet reaped
        time.sleep(0.1)
    return False


def load_case_for(project: Path) -> LoadCase:
    """Fixed at x min, pushed down at x max, on the 20 x 10 x 5 mm box."""
    surface: trimesh.Trimesh = read_3mf(project).objects[0].mesh()
    normals, centres = surface.face_normals, surface.triangles_center
    x0, x1 = surface.bounds[:, 0]
    left = np.flatnonzero((normals[:, 0] < -0.99) & (centres[:, 0] < x0 + 1e-6))
    right = np.flatnonzero((normals[:, 0] > 0.99) & (centres[:, 0] > x1 - 1e-6))
    return LoadCase(
        name="bend",
        supports=(FixedSupport(name="wall", faces=tuple(left.tolist())),),
        loads=(ForceLoad(name="tip", faces=tuple(right.tolist()), force=("0 N", "0 N", "-10 N")),),
    )


@pytest.fixture
def request_for(make_bambu_3mf, monkeypatch, tmp_path):  # noqa: F811
    monkeypatch.setenv("FEA3D_CACHE", str(tmp_path / "cache"))

    def make(**changes) -> AnalysisRequest:
        project = make_bambu_3mf()
        fields = {
            "project_3mf": str(project),
            "object": "2",
            "load_case": load_case_for(project),
            "edge_length": 2.0,
            "rve_voxels_per_line": 1.5,
        }
        return AnalysisRequest(**{**fields, **changes})

    return make


def test_table_densities():
    assert table_densities(0.4) == [0.3, 0.4, 0.5]
    assert table_densities(0.03) == [0.05, 0.1]
    assert table_densities(0.9) == [0.6, 0.8]


def test_full_analysis_in_its_own_process(request_for, tmp_path):
    destination = tmp_path / "results"
    job = ComputeJob(request_for(), destination)
    job.start()
    events = list(job.events(timeout=300))
    stages = [e.data["stage"] for e in events if e.kind == "progress"]
    assert stages[:4] == ["read", "orient", "regions", "mesh"]
    assert stages[-1] == "done"
    assert events[-1].kind == "done"
    assert job.state is JobState.DONE
    assert sorted(p.name for p in destination.iterdir()) == ["fields.vtu", "results.yaml"]
    summary = yaml.safe_load((destination / "results.yaml").read_text())
    assert summary["load_case"] == "bend"
    assert summary["safety_factor"]["low"] < summary["safety_factor"]["nominal"]
    assert summary["equilibrium_error"] < 1e-8
    assert summary["max_displacement_mm"] > 0
    assert len(summary["critical_points"]) >= 1
    assert not job.work_folder.exists()  # the temporary folder is gone


def test_errors_come_back_as_messages(request_for, tmp_path):
    destination = tmp_path / "results"
    job = ComputeJob(request_for(project_3mf=str(tmp_path / "missing.3mf")), destination)
    job.start()
    assert job.wait(timeout=120) is JobState.FAILED
    assert "missing.3mf" in job.error
    assert not destination.exists()
    assert not job.work_folder.exists()


def test_a_long_analysis_is_cancelled_without_leftovers(request_for, tmp_path):
    """Pedido 16's acceptance test: cancel in the middle of the mesh (fTetWild running in
    a process of its own), and nothing is left: processes, temporary files, results."""
    destination = tmp_path / "results"
    job = ComputeJob(request_for(edge_length=0.3), destination)
    job.start()
    for event in job.events(timeout=120):
        if event.kind == "progress" and event.data["stage"] == "mesh":
            break
    time.sleep(1.5)  # let fTetWild get going
    folder = job.work_folder
    assert folder.exists()
    job.cancel()
    assert job.state is JobState.CANCELLED
    assert not folder.exists()
    assert not destination.exists()
    assert group_is_gone(job.pid)
    assert list(job.events(timeout=5))[-1].kind == "cancelled"
    job.cancel()  # cancelling twice is harmless


def test_destination_must_be_empty(request_for, tmp_path):
    destination = tmp_path / "results"
    destination.mkdir()
    (destination / "old.txt").write_text("x")
    with pytest.raises(FileExistsError):
        ComputeJob(request_for(), destination).start()


def test_stopping_inside_the_process(request_for, tmp_path):
    seen = []
    with pytest.raises(Cancelled, match="mesh"):
        run_analysis(
            request_for(),
            tmp_path / "out",
            report=lambda stage, fraction, message: seen.append(stage),
            should_stop=lambda: "regions" in seen,
        )
    assert seen == ["read", "orient", "regions"]


def test_turning_the_part_turns_its_loads(request_for, tmp_path):
    from fea3d.compute.pipeline import _turned_load_case, rotation_matrix
    from fea3d.core.schemas.printing import Orientation

    case = request_for().load_case
    R = rotation_matrix(Orientation(rx=90))
    turned = _turned_load_case(case, R)
    assert turned.loads[0].force == pytest.approx((0, 10, 0), abs=1e-12)
    assert turned.supports == case.supports
    assert tempfile.gettempdir()  # the test process keeps its own temporary folder


def test_several_load_cases_on_one_mesh(request_for, tmp_path):
    """Pedido 26: every case is solved; the top level shows the governing one."""
    from fea3d.compute.pipeline import run_analysis

    bend = request_for().load_case
    light = bend.model_copy(
        update={
            "name": "light",
            "loads": (bend.loads[0].model_copy(update={"force": (0.0, 0.0, -2.0)}),),
        }
    )
    request = request_for(load_case=None, load_cases=(light, bend))
    output = run_analysis(request, tmp_path / "out")
    summary = yaml.safe_load(output.summary_file.read_text())
    assert summary["load_case"] == "bend"  # 10 N is worse than 2 N
    names = [case["name"] for case in summary["cases"]]
    assert names == ["light", "bend"]
    light_sf, bend_sf = (case["safety_factor"] for case in summary["cases"])
    assert light_sf == pytest.approx(5 * bend_sf, rel=1e-6)  # linear: 5 x less force
    for case in summary["cases"]:
        folder = tmp_path / "out" / case["folder"]
        assert (folder / "fields.vtu").exists()
        assert yaml.safe_load((folder / "results.yaml").read_text())["load_case"] == case["name"]


def test_a_request_needs_a_load_case(request_for):
    with pytest.raises(ValueError, match="needs a load case"):
        request_for(load_case=None)
