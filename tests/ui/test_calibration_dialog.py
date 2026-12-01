"""The calibration assistant (pedido 36) and the service conditions in the panel (37).
Marked gui."""

import pytest

pytestmark = pytest.mark.gui

QtWidgets = pytest.importorskip("PySide6.QtWidgets")

from fea3d.core.materials.library import load_library  # noqa: E402
from fea3d.lab.bench import record  # noqa: E402
from fea3d.ui.calibration_dialog import CalibrationDialog  # noqa: E402
from fea3d.ui.load_panel import LoadCasePanel  # noqa: E402
from fea3d.ui.preferences import Preferences  # noqa: E402

from ..lab.test_lab import synthetic_lines  # noqa: E402


@pytest.fixture(scope="module")
def app():
    return QtWidgets.QApplication.instance() or QtWidgets.QApplication([])


def csv_tests(tmp_path, prefix, moduli):
    paths = []
    for k, E in enumerate(moduli):
        path = tmp_path / f"{prefix}{k}.csv"
        record(synthetic_lines(E=E), path)
        paths.append(path)
    return paths


def test_assistant_calibrates_and_saves(app, tmp_path):
    library = {m.id: m for m in load_library()}
    target = tmp_path / "materials.yaml"
    dialog = CalibrationDialog(library, library_path=target)
    save = dialog.buttons.button(QtWidgets.QDialogButtonBox.StandardButton.Save)
    assert not save.isEnabled()
    dialog.name.setText("My PLA")
    dialog.set_files("1", csv_tests(tmp_path, "x", (3300, 3400, 3350)))
    dialog.set_files("2", csv_tests(tmp_path, "y", (2900, 3000, 2950)))
    dialog.set_files("3", csv_tests(tmp_path, "z", (2500, 2550, 2450)))
    assert save.isEnabled()
    assert dialog.rows["3"][2].text().startswith("3 tests: E 2500 MPa")
    saved = []
    dialog.saved.connect(saved.append)
    dialog.save()
    assert saved == ["my_pla"]
    material = load_library(target)["my_pla"]
    assert material.calibrated
    assert material.elasticity.E1 == pytest.approx(3350, rel=1e-3)


def test_panel_uses_the_user_library_and_the_service(app, tmp_path, monkeypatch):
    monkeypatch.setenv("FEA3D_USER_DATA", str(tmp_path))
    panel = LoadCasePanel()
    panel.set_preferences(Preferences(language="en", decimal="point"))
    panel.temperature.setValue(55)
    assert "In service: stiffness ×0.50" in panel.material_info.text()
    assert panel.temperature_row.modified
    library = {m.id: m for m in load_library()}
    dialog = CalibrationDialog(library, library_path=tmp_path / "materials.yaml")
    dialog.set_files("1", csv_tests(tmp_path, "a", (3300, 3400, 3350)))
    dialog.save()
    panel._load_materials()
    assert panel.material.findData(dialog.material().id) >= 0
    panel.project, panel.object_id = tmp_path / "x.3mf", 1
    request = panel.request()
    assert request.service_temperature == 55
    assert request.material_files == (str(tmp_path / "materials.yaml"),)
