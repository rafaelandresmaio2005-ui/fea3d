"""The report of an analysis (pedido 29): PNG maps, VTK fields and the PDF."""

import numpy as np
import pytest
import yaml

pv = pytest.importorskip("pyvista")
pytest.importorskip("weasyprint")

from fea3d.report import TEXTS, context, export_vtk, main, render_maps, write_report  # noqa: E402


@pytest.fixture
def results(tmp_path):
    grid = pv.ImageData(dimensions=(6, 4, 3), spacing=(2, 2, 1)).cast_to_unstructured_grid()
    grid.cell_data["safety_factor"] = np.linspace(1.5, 6, grid.n_cells)
    grid.cell_data["s33"] = np.linspace(-2, 3, grid.n_cells)
    grid.point_data["displacement_magnitude"] = np.linspace(0, 0.2, grid.n_points)
    grid.save(tmp_path / "fields.vtu")
    summary = {
        "load_case": "Heavy",
        "safety_factor": {"low": 1.05, "nominal": 1.5, "high": 1.95},
        "max_displacement_mm": 0.2,
        "max_von_mises_mpa": 12.5,
        "mass_g": 8.4,
        "critical_points": [
            {
                "position_mm": [1.0, 2.0, 0.5],
                "region": "walls",
                "safety_factor": 1.5,
                "mode": "between layers (Z)",
                "local_stress_mpa": [0, 0, 3, 0, 0, 0],
            },
        ],
        "notes": ["M5: preload 500 N on 30.6 mm² under the head, 16.3 MPa"],
        "fields_file": "fields.vtu",
        "inputs": {
            "project": "bracket.3mf",
            "object": "bracket.stl",
            "material": {
                "id": "pla",
                "name": "PLA",
                "calibrated": False,
                "E1_mpa": 3200,
                "E2_mpa": 2900,
                "E3_mpa": 2600,
                "Xt_mpa": 50,
                "Zt_mpa": 25,
            },
            "slicer": {"wall_loops": "2", "sparse_infill_density": "15%"},
            "mesh": {"edge_length_mm": 2.0, "order": 2, "elements": 1234},
            "load_cases": [
                {
                    "name": "Heavy",
                    "items": [
                        {"name": "Fixed support 1", "kind": "fixed", "value": "", "faces": 2},
                        {
                            "name": "M5",
                            "kind": "bolt",
                            "value": "holds, preload 500 N",
                            "faces": 48,
                        },
                    ],
                },
            ],
        },
        "cases": [
            {
                "name": "Light",
                "folder": "cases/01",
                "safety_factor": 7.5,
                "max_displacement_mm": 0.04,
            },
            {
                "name": "Heavy",
                "folder": "cases/02",
                "safety_factor": 1.5,
                "max_displacement_mm": 0.2,
            },
        ],
    }
    (tmp_path / "results.yaml").write_text(yaml.safe_dump(summary, allow_unicode=True))
    return tmp_path


def test_maps_are_drawn(results, tmp_path):
    maps = render_maps(results, tmp_path / "png", size=(300, 240))
    assert sorted(maps) == ["displacement", "s33", "safety_factor"]
    for path in maps.values():
        assert path.read_bytes()[:8] == b"\x89PNG\r\n\x1a\n"


def test_the_report_has_everything(results, tmp_path):
    maps = {"safety_factor": tmp_path / "sf.png"}
    data = context(results, maps, "pt")
    assert data["t"] is TEXTS["pt"]
    assert data["safety_factor"]["nominal"] == 1.5
    assert [c["name"] for c in data["cases"]] == ["Light", "Heavy"]
    assert data["maps"][0]["title"] == "Coeficiente de segurança (Tsai-Wu)"
    pdf = write_report(results, tmp_path / "report.pdf", language="pt")
    content = pdf.read_bytes()
    assert content[:5] == b"%PDF-"
    assert len(content) > 20_000  # with the three maps in it


def test_fields_for_paraview(results, tmp_path):
    legacy = export_vtk(results, tmp_path / "out.vtk")
    assert legacy.read_bytes()[:14] == b"# vtk DataFile"
    again = pv.read(legacy)
    assert "safety_factor" in again.cell_data
    xml = export_vtk(results, tmp_path / "out.vtu")
    assert pv.read(xml).n_cells == again.n_cells


def test_command_line(results, tmp_path, capsys):
    assert (
        main([str(results), "-o", str(tmp_path / "r.pdf"), "--vtk", str(tmp_path / "f.vtu")]) == 0
    )
    assert (tmp_path / "r.pdf").exists()
    assert (tmp_path / "f.vtu").exists()
    assert main([str(tmp_path / "nothing")]) == 2
