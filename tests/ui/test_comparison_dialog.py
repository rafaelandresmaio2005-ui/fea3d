"""The six orientations side by side in the window (pedido 20). Marked gui."""

import re
from pathlib import Path

import pytest

pytestmark = pytest.mark.gui

QtWidgets = pytest.importorskip("PySide6.QtWidgets")

from fea3d.compute.compare import ComparisonRow  # noqa: E402
from fea3d.ui import comparison_dialog as dialog_module  # noqa: E402
from fea3d.ui.comparison_dialog import ComparisonDialog  # noqa: E402
from fea3d.ui.i18n import TRANSLATIONS, read_ts  # noqa: E402
from fea3d.ui.preferences import Preferences  # noqa: E402


@pytest.fixture(scope="module")
def app():
    return QtWidgets.QApplication.instance() or QtWidgets.QApplication([])


def rows(tmp_path) -> list[ComparisonRow]:
    out = []
    for name, sf in (("as_printed", 2.0), ("upside_down", 3.5), ("front_down", 1.2)):
        folder = tmp_path / name
        folder.mkdir()
        (folder / "results.yaml").write_text("{}")
        out.append(
            ComparisonRow(
                name, (0, 0, 0), folder, (0.7 * sf, sf, 1.3 * sf), 0.05, "between layers (Z)"
            )
        )
    out.append(ComparisonRow("left_down", (0, 90, 0), None, None, None, None, error="mesh failed"))
    return out


def test_table_side_by_side(app, tmp_path):
    dialog = ComparisonDialog(rows(tmp_path), Preferences(language="en", decimal="comma"))
    table = dialog.table
    assert table.rowCount() == 4
    assert table.item(0, 0).text() == "As printed"
    assert table.item(1, 1).text() == "3,50 (2,45–4,55)"
    assert table.item(0, 2).text() == "0,05 mm"
    assert table.item(1, 0).font().bold()  # the best orientation
    assert not table.item(0, 0).font().bold()
    assert table.item(3, 1).text() == "failed"


def test_double_click_opens_the_results(app, tmp_path):
    dialog = ComparisonDialog(rows(tmp_path), Preferences(language="en"))
    opened = []
    dialog.row_opened.connect(opened.append)
    dialog.table.cellDoubleClicked.emit(2, 1)
    assert opened == [str(tmp_path / "front_down")]
    dialog.table.cellDoubleClicked.emit(3, 0)  # failed: nothing to open
    assert len(opened) == 1


def test_every_text_of_the_dialog_has_a_portuguese_translation():
    table = read_ts(TRANSLATIONS / "fea3d_pt.ts")
    source = Path(dialog_module.__file__).read_text(encoding="utf-8")
    for text in re.findall(r'self\.tr\(\s*"([^"]+)"', source):
        assert ("ComparisonDialog", text) in table, text
