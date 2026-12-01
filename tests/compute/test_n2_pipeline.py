"""N2 in the app's analysis (G-code -> voxels -> bricks), on the test box."""

import re

import pytest
import yaml

from fea3d.compute.n2 import feature_regions
from fea3d.compute.pipeline import AnalysisRequest, run_analysis
from fea3d.core.geometry.regions import Region
from fea3d.core.solver.static import SolverError
from fea3d.core.verification.n2_beam import Bar, bar_gcode

from ..core.slicer.conftest import make_bambu_3mf  # noqa: F401 (fixture)
from .test_executor import load_case_for


def box_gcode(path):
    """The 20 x 10 x 5 mm test box (centred on x, y = 0) printed solid at 45/135."""
    lines = []
    for line in bar_gcode(Bar(length=20.0, width=10.0, height=5.0)):
        line = re.sub(r"X(-?[\d.]+)", lambda m: f"X{float(m.group(1)) - 10:.4f}", line)
        line = re.sub(r"Y(-?[\d.]+)", lambda m: f"Y{float(m.group(1)) - 5:.4f}", line)
        lines.append(line)
    path.write_text("\n".join(lines) + "\n")
    return path


def test_line_types_become_regions():
    names = ("Outer wall", "Inner wall", "Sparse infill", "Internal solid infill", "Top surface")
    assert list(feature_regions(names)) == [
        Region.WALL, Region.WALL, Region.INFILL, Region.SOLID, Region.SOLID,
    ]  # fmt: skip


def test_n2_analysis_of_the_box(make_bambu_3mf, tmp_path, monkeypatch):  # noqa: F811
    monkeypatch.setenv("FEA3D_CACHE", str(tmp_path / "cache"))
    project = make_bambu_3mf()
    request = AnalysisRequest(
        project_3mf=str(project),
        object="2",
        load_case=load_case_for(project),
        level="n2",
        gcode=str(box_gcode(tmp_path / "box.gcode")),
    )
    output = run_analysis(request, tmp_path / "n2")
    summary = yaml.safe_load(output.summary_file.read_text())
    assert summary["inputs"]["level"] == "N2"
    assert summary["equilibrium_error"] < 1e-6
    assert summary["max_displacement_mm"] > 0
    assert summary["mass_g"] == pytest.approx(20 * 10 * 5 * 1.24e-3, rel=0.03)
    assert summary["safety_factor"]["nominal"] > 0
    import pyvista as pv

    fields = pv.read(output.fields_file)
    assert {"safety_factor", "s33", "von_mises"} <= set(fields.cell_data)
    assert "displacement" in fields.point_data
    # A solid box bent as a cantilever: about what a solid N1 bar does (N1 here has
    # walls and infill, so N2, all solid, is the stiffer of the two).
    n1 = run_analysis(request.model_copy(update={"level": "n1"}), tmp_path / "n1")
    assert output.max_displacement < n1.max_displacement


def test_n2_needs_the_gcode_and_no_bolts(make_bambu_3mf, tmp_path):  # noqa: F811
    project = make_bambu_3mf()
    request = AnalysisRequest(
        project_3mf=str(project), object="2", load_case=load_case_for(project), level="n2"
    )
    with pytest.raises(SolverError, match="needs the sliced G-code"):
        run_analysis(request, tmp_path / "a")
    from fea3d.core.schemas.printing import Orientation

    turned = request.model_copy(
        update={"gcode": str(box_gcode(tmp_path / "b.gcode")), "orientation": Orientation(rx=90)}
    )
    with pytest.raises(SolverError, match="no orientation"):
        run_analysis(turned, tmp_path / "b")
