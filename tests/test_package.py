"""Package layout and the rule that the calculation side never imports Qt."""

import importlib
import os
import subprocess
import sys
from pathlib import Path

import pytest

import fea3d

SRC = Path(__file__).resolve().parents[1] / "src"
QT_TOP_LEVEL = ("PySide6", "PySide6QtAds", "pyvistaqt", "qtpy", "shiboken6")

# Runs in a fresh interpreter: Qt modules already loaded by other tests would hide a violation.
# Imports every module under the package, so modules added in later requests are covered too.
_CHECK_NO_QT = """
import importlib, pkgutil, sys
pkg = importlib.import_module(sys.argv[1])
for info in pkgutil.walk_packages(pkg.__path__, pkg.__name__ + "."):
    importlib.import_module(info.name)
qt = set(sys.argv[2].split(","))
print(",".join(sorted(m for m in sys.modules if m.split(".")[0] in qt)))
"""


def test_version_is_set():
    assert isinstance(fea3d.__version__, str)
    assert fea3d.__version__


@pytest.mark.parametrize("subpackage", ["core", "compute", "ui"])
def test_subpackage_imports(subpackage):
    importlib.import_module(f"fea3d.{subpackage}")


@pytest.mark.parametrize("subpackage", ["core", "compute"])
def test_calculation_side_does_not_import_qt(subpackage):
    env = {
        **os.environ,
        "PYTHONPATH": os.pathsep.join([str(SRC), os.environ.get("PYTHONPATH", "")]),
    }
    result = subprocess.run(
        [sys.executable, "-c", _CHECK_NO_QT, f"fea3d.{subpackage}", ",".join(QT_TOP_LEVEL)],
        capture_output=True,
        text=True,
        env=env,
        check=False,
    )
    assert result.returncode == 0, result.stderr
    assert result.stdout.strip() == "", f"fea3d.{subpackage} imports Qt: {result.stdout.strip()}"
