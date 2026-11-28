"""Recommended settings and their 3MF (pedidos 27 and 28). Marked gui."""

import pytest
import yaml

pytestmark = pytest.mark.gui

QtWidgets = pytest.importorskip("PySide6.QtWidgets")

from fea3d.core.slicer.model3mf import read_3mf  # noqa: E402
from fea3d.ui.preferences import Preferences  # noqa: E402
from fea3d.ui.recommend_dialog import GoalDialog, RecommendationDialog  # noqa: E402

from ..core.slicer.conftest import make_bambu_3mf  # noqa: E402, F401 (fixture)


@pytest.fixture(scope="module")
def app():
    return QtWidgets.QApplication.instance() or QtWidgets.QApplication([])


PICK = {
    "settings": {
        "wall_loops": "2",
        "sparse_infill_density": "20%",
        "top_shell_layers": "3",
        "bottom_shell_layers": "3",
    },
    "predicted": {"safety_factor": 2.3, "max_displacement_mm": 0.12, "mass_g": 8.1},
    "confirmed": {"safety_factor": 2.2, "max_displacement_mm": 0.13, "mass_g": 8.0},
    "meets_goal": True,
    "folder": "confirm/1",
}


def test_goal_dialog(app):
    dialog = GoalDialog(Preferences(language="en", decimal="point").with_unit("length", "cm"))
    dialog.safety.setValue(3)
    assert dialog.goal().max_deflection is None
    dialog.limit.setChecked(True)
    dialog.deflection.setValue(0.05)  # cm
    goal = dialog.goal()
    assert goal.safety_factor == 3
    assert goal.max_deflection == pytest.approx(0.5)  # mm


def test_recommendation_table_and_export(app, make_bambu_3mf, tmp_path):  # noqa: F811
    project = make_bambu_3mf()
    folder = tmp_path / "rec"
    folder.mkdir()
    data = {
        "goal": {"safety_factor": 2.0, "max_deflection": None},
        "samples": [{"error": None}] * 9 + [{"error": "mesh failed"}],
        "fit_quality": {"safety_factor_r2": 0.97},
        "recommended": [PICK],
        "error": None,
    }
    (folder / "recommendation.yaml").write_text(yaml.safe_dump(data))
    obj = read_3mf(project).objects[0]
    dialog = RecommendationDialog(
        folder, project, obj.id, Preferences(language="en", decimal="point")
    )
    assert "9 of 10 sampled analyses worked." in dialog.summary.text()
    assert dialog.table.rowCount() == 1
    assert dialog.table.item(0, 0).text() == "2"
    assert dialog.table.item(0, 4).text() == "2.20"
    assert dialog.table.item(0, 7).text() == "✓"
    shown = []
    dialog.results_requested.connect(shown.append)
    dialog.show_results()
    assert shown == [str(folder / "confirm" / "1")]
    out = dialog.export(tmp_path / "out.3mf")
    model = read_3mf(out)
    assert model.settings_for(model.object(obj.id))["sparse_infill_density"] == "20%"


def test_no_recommendation(app, make_bambu_3mf, tmp_path):  # noqa: F811
    (tmp_path / "recommendation.yaml").write_text(
        yaml.safe_dump({"goal": {"safety_factor": 50}, "samples": [], "recommended": []})
    )
    dialog = RecommendationDialog(tmp_path, make_bambu_3mf(), 2, Preferences(language="en"))
    assert "No setting in the range reaches the goal." in dialog.summary.text()
    assert not dialog.export_button.isEnabled()


def test_exports_from_the_window(app, tmp_path, monkeypatch):
    """File > Export: the PDF report, the maps and the fields of the results shown."""
    from PySide6.QtCore import QSettings

    from fea3d.ui.main_window import MainWindow

    from .test_load_cases import write_results

    write_results(tmp_path / "res", "Case", 3.0)
    window = MainWindow(QSettings(str(tmp_path / "s.ini"), QSettings.Format.IniFormat))
    try:
        assert not window.report_action.isEnabled()
        window.open_results(str(tmp_path / "res"))
        assert window.report_action.isEnabled()
        pdf = window.export_report(str(tmp_path / "r.pdf"))
        assert pdf.read_bytes()[:5] == b"%PDF-"
        assert len(window.export_maps(str(tmp_path / "png"))) == 3
        assert window.export_fields(str(tmp_path / "f.vtk")).exists()
    finally:
        window.close()
