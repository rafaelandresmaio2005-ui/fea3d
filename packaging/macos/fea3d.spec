# PyInstaller spec of FEA3D.app (pedido 39). Built by build.sh, not by hand.
# ruff: noqa
import re
from pathlib import Path

from PyInstaller.utils.hooks import collect_data_files, collect_dynamic_libs, collect_submodules

ROOT = Path(SPECPATH).parents[1]
SRC = ROOT / "src"
VERSION = re.search(r'__version__ = "([^"]+)"', (SRC / "fea3d" / "__init__.py").read_text()).group(1)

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
    excludes=["tkinter", "pytest", "ruff", "IPython", "matplotlib.tests"],
)
pyz = PYZ(a.pure)
exe = EXE(
    pyz,
    a.scripts,
    [],
    exclude_binaries=True,
    name="FEA3D",
    console=False,
    target_arch="arm64",
    codesign_identity=None,  # signed afterwards by build.sh, with the entitlements
)
coll = COLLECT(exe, a.binaries, a.datas, name="FEA3D")
app = BUNDLE(
    coll,
    name="FEA3D.app",
    icon=str(Path(SPECPATH) / "FEA3D.icns"),
    bundle_identifier="pt.fea3d.app",
    info_plist={
        "CFBundleShortVersionString": VERSION,
        "CFBundleVersion": VERSION,
        "LSMinimumSystemVersion": "14.0",
        "NSHighResolutionCapable": True,
        "CFBundleDocumentTypes": [
            {
                "CFBundleTypeName": "3MF project",
                "CFBundleTypeExtensions": ["3mf"],
                "CFBundleTypeRole": "Viewer",
                "LSHandlerRank": "Alternate",
            }
        ],
    },
)
