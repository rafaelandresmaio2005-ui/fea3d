# PyInstaller spec of FEA3D for Windows (x64). Built on Windows by build.ps1.
# ruff: noqa
import re
from pathlib import Path

from PyInstaller.utils.hooks import collect_data_files, collect_dynamic_libs, collect_submodules

ROOT = Path(SPECPATH).parents[1]
SRC = ROOT / "src"

datas = [
    (str(SRC / "fea3d/ui/translations"), "fea3d/ui/translations"),
    (str(SRC / "fea3d/ui/assets"), "fea3d/ui/assets"),
    (str(SRC / "fea3d/core/materials/data"), "fea3d/core/materials/data"),
    (str(SRC / "fea3d/report/templates"), "fea3d/report/templates"),
]
datas += collect_data_files("pyvista") + collect_data_files("skfem") + collect_data_files("weasyprint")
binaries = (
    collect_dynamic_libs("lib3mf")
    + collect_dynamic_libs("gmsh")
    + collect_dynamic_libs("pytetwild")
    + collect_dynamic_libs("manifold3d")
)
hidden = (
    collect_submodules("fea3d")
    + collect_submodules("vtkmodules")
    + collect_submodules("skfem")
    + ["PySide6QtAds", "pyvistaqt", "pyamg", "numba", "meshio", "trimesh"]
)

a = Analysis(
    [str(SRC / "fea3d/ui/app.py")],
    pathex=[str(SRC)],
    binaries=binaries,
    datas=datas,
    hiddenimports=hidden,
    excludes=["tkinter", "pytest", "ruff", "IPython"],
)
pyz = PYZ(a.pure)
exe = EXE(
    pyz,
    a.scripts,
    [],
    exclude_binaries=True,
    name="FEA3D",
    console=False,
    icon=str(Path(SPECPATH) / "FEA3D.ico"),
)
coll = COLLECT(exe, a.binaries, a.datas, name="FEA3D")
