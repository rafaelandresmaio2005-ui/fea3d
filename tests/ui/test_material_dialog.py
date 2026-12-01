"""Make a material of one's own. Marked gui."""

import pytest

pytestmark = pytest.mark.gui

QtWidgets = pytest.importorskip("PySide6.QtWidgets")

from fea3d.core.materials.library import load_library  # noqa: E402
from fea3d.ui.material_dialog import MaterialDialog  # noqa: E402


@pytest.fixture(scope="module")
def app():
    return QtWidgets.QApplication.instance() or QtWidgets.QApplication([])


def test_new_material_from_a_datasheet(app, tmp_path):
    library = {m.id: m for m in load_library()}
    target = tmp_path / "materials.yaml"
    dialog = MaterialDialog(library, library_path=target)
    save = dialog.buttons.button(QtWidgets.QDialogButtonBox.StandardButton.Save)
    assert not save.isEnabled()
    assert dialog.status.text() == "Give the material a name."
    dialog.base.setCurrentIndex(dialog.base.findData("petg"))
    assert dialog.fields["E1"].value() == library["petg"].elasticity.E1
    dialog.name.setText("PETG Brand X")
    dialog.fields["E1"].setValue(2200)
    dialog.fields["Zt"].setValue(30)
    dialog.density.setValue(1.27)
    assert save.isEnabled()
    saved = []
    dialog.saved.connect(saved.append)
    dialog.save()
    assert saved == ["petg_brand_x"]
    material = load_library(target)["petg_brand_x"]
    assert material.elasticity.E1 == 2200
    assert material.strength.Zt == 30
    assert material.density == pytest.approx(1.27e-9)
    assert not material.calibrated


def test_unphysical_constants_are_refused(app, tmp_path):
    library = {m.id: m for m in load_library()}
    dialog = MaterialDialog(library, library_path=tmp_path / "m.yaml")
    dialog.name.setText("Bad")
    dialog.fields["nu12"].setValue(0.98)
    dialog.fields["nu13"].setValue(0.98)
    dialog.fields["nu23"].setValue(0.98)
    assert dialog.status.text().startswith("These constants are not physical")
    assert not dialog.buttons.button(QtWidgets.QDialogButtonBox.StandardButton.Save).isEnabled()
